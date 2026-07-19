from functools import lru_cache
import hashlib
import json
import os
import tempfile
import zipfile
from collections import Counter

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem


VALID_FRAGMENT_TYPES = {"molecule", "core", "substituent"}


def safe_norm(tensor, dim=-1, keepdim=False, eps=1e-8):
    squared = torch.sum(tensor * tensor, dim=dim, keepdim=keepdim)
    return torch.sqrt(torch.clamp(squared, min=eps))


def normalize_vector(vectors, eps=1e-8):
    return vectors / safe_norm(vectors, dim=-1, keepdim=True, eps=eps)


def relative_vector(src_pos, dst_pos):
    return dst_pos - src_pos


def pairwise_distance(relative_vec, eps=1e-8):
    return safe_norm(relative_vec, dim=-1, keepdim=True, eps=eps)


def canonicalize_smiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for conformer generation: {smiles}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _normalize_fragment_type(fragment_type):
    if fragment_type not in VALID_FRAGMENT_TYPES:
        raise ValueError(f"Unsupported fragment_type: {fragment_type}")
    return fragment_type


def _get_cache_settings(args):
    return {
        "cache_dir": args["CONFORMER_CACHE_DIR"],
        "version": args["CONFORMER_VERSION"],
        "seed": int(args["CONFORMER_SEED"]),
        "rebuild": bool(args.get("REBUILD_CONFORMER_CACHE", False)),
    }


def _build_cache_key(fragment_type, canonical_smiles, version, seed):
    return f"{fragment_type}|{canonical_smiles}|{version}|{seed}"


def _cache_record_path(cache_dir, fragment_type, canonical_smiles, version, seed):
    digest = hashlib.sha256(
        _build_cache_key(fragment_type, canonical_smiles, version, seed).encode("utf-8")
    ).hexdigest()
    filename = f"{fragment_type}_{seed}_{digest}.npz"
    return os.path.join(cache_dir, version, fragment_type, filename)


def _serialize_record(record):
    payload = dict(record)
    coords = payload.pop("coords_3d")
    if coords is None:
        coords = np.empty((0, 3), dtype=np.float32)
    else:
        coords = np.asarray(coords, dtype=np.float32)
    return payload, coords


def _write_cache_record(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload, coords = _serialize_record(record)
    fd, temp_path = tempfile.mkstemp(
        suffix=".npz",
        prefix=os.path.basename(path) + ".tmp_",
        dir=os.path.dirname(path),
    )
    os.close(fd)
    try:
        np.savez_compressed(
        temp_path,
        metadata=np.array(json.dumps(payload, ensure_ascii=True)),
        coords_3d=coords,
        )
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@lru_cache(maxsize=8192)
def _read_cache_record(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        coords = data["coords_3d"].astype(np.float32)
    metadata["coords_3d"] = None if coords.size == 0 else coords
    return metadata


def _safe_remove_corrupted_cache(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _build_embed_molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for conformer generation: {smiles}")

    mol_with_h = Chem.AddHs(Chem.Mol(mol))
    embed_mol = Chem.RWMol(mol_with_h)
    used_dummy_fallback = False
    for atom in embed_mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            used_dummy_fallback = True
            atom.SetAtomicNum(6)
            atom.SetFormalCharge(0)
            atom.SetNoImplicit(False)
            atom.SetNumExplicitHs(0)
            atom.SetIsAromatic(False)
    embed_mol = embed_mol.GetMol()

    if used_dummy_fallback:
        embed_mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(
            embed_mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_FINDRADICALS
            | Chem.SanitizeFlags.SANITIZE_KEKULIZE
            | Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
            | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
            | Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION
            | Chem.SanitizeFlags.SANITIZE_SYMMRINGS,
        )

    return mol, embed_mol, used_dummy_fallback


def _iter_embed_param_candidates(seed, fragment_type):
    factories = []

    if hasattr(AllChem, "ETKDGv3"):
        factories.append(("ETKDGv3", AllChem.ETKDGv3))
    if hasattr(AllChem, "srETKDGv3"):
        factories.append(("srETKDGv3", AllChem.srETKDGv3))
    if hasattr(AllChem, "ETKDGv2"):
        factories.append(("ETKDGv2", AllChem.ETKDGv2))
    if hasattr(AllChem, "ETKDG"):
        factories.append(("ETKDG", AllChem.ETKDG))

    policy_levels = [
        {
            "policy": "strict",
            "use_random_coords": False,
            "enforce_chirality": True,
            "use_basic_knowledge": True,
            "use_exp_torsion": True,
            "ignore_smoothing_failures": False,
            "box_size_mult": 2.0,
        },
        {
            "policy": "strict",
            "use_random_coords": True,
            "enforce_chirality": True,
            "use_basic_knowledge": True,
            "use_exp_torsion": True,
            "ignore_smoothing_failures": False,
            "box_size_mult": 2.0,
        },
        {
            "policy": "relaxed",
            "use_random_coords": True,
            "enforce_chirality": False,
            "use_basic_knowledge": True,
            "use_exp_torsion": True,
            "ignore_smoothing_failures": True,
            "box_size_mult": 3.0,
        },
        {
            "policy": "relaxed",
            "use_random_coords": True,
            "enforce_chirality": False,
            "use_basic_knowledge": False,
            "use_exp_torsion": False,
            "ignore_smoothing_failures": True,
            "box_size_mult": 4.0,
        },
    ]

    if fragment_type != "molecule":
        policy_levels.append(
            {
                "policy": "relaxed_fragment",
                "use_random_coords": True,
                "enforce_chirality": False,
                "use_basic_knowledge": False,
                "use_exp_torsion": False,
                "ignore_smoothing_failures": True,
                "box_size_mult": 5.0,
            }
        )

    for method_name, factory in factories:
        for policy in policy_levels:
            params = factory()
            params.randomSeed = int(seed)
            params.useRandomCoords = policy["use_random_coords"]
            params.maxAttempts = 1000
            params.pruneRmsThresh = -1.0
            if hasattr(params, "enforceChirality"):
                params.enforceChirality = policy["enforce_chirality"]
            if hasattr(params, "useBasicKnowledge"):
                params.useBasicKnowledge = policy["use_basic_knowledge"]
            if hasattr(params, "useExpTorsionAnglePrefs"):
                params.useExpTorsionAnglePrefs = policy["use_exp_torsion"]
            if hasattr(params, "ignoreSmoothingFailures"):
                params.ignoreSmoothingFailures = policy["ignore_smoothing_failures"]
            if hasattr(params, "randNegEig"):
                params.randNegEig = True
            if hasattr(params, "boxSizeMult"):
                params.boxSizeMult = policy["box_size_mult"]
            if hasattr(params, "trackFailures"):
                params.trackFailures = True
            suffix_parts = []
            if policy["use_random_coords"]:
                suffix_parts.append("random")
            if not policy["enforce_chirality"]:
                suffix_parts.append("noChiral")
            if policy["ignore_smoothing_failures"]:
                suffix_parts.append("ignoreSmooth")
            if not policy["use_basic_knowledge"]:
                suffix_parts.append("noBasicKnowledge")
            if not policy["use_exp_torsion"]:
                suffix_parts.append("noExpTorsion")
            suffix = f"+{'+'.join(suffix_parts)}" if suffix_parts else ""
            yield {
                "embed_method": f"{method_name}{suffix}",
                "params": params,
                "chirality_mode": policy["policy"],
            }


def _optimize_embedded_molecule(mol):
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol)
    if mmff_props is not None:
        try:
            status = AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", maxIters=500)
            return ("MMFF", "converged" if status == 0 else f"status_{status}")
        except Exception:
            pass

    try:
        status = AllChem.UFFOptimizeMolecule(mol, maxIters=500)
        return ("UFF", "converged" if status == 0 else f"status_{status}")
    except Exception:
        return ("NONE", "not_attempted_or_failed")


def _serialize_failure_counts(params):
    if not hasattr(params, "GetFailureCounts"):
        return None
    try:
        failure_counts = params.GetFailureCounts()
    except Exception:
        return None
    if failure_counts is None:
        return None
    return {f"code_{idx}": int(count) for idx, count in enumerate(failure_counts) if int(count) != 0}


def _prepare_nostereo_smiles(smiles):
    probe = Chem.MolFromSmiles(smiles)
    if probe is None:
        raise ValueError(f"Invalid SMILES for conformer generation: {smiles}")
    probe = Chem.Mol(probe)
    Chem.RemoveStereochemistry(probe)
    return Chem.MolToSmiles(probe, canonical=True, isomericSmiles=False)


def _build_variant_specs(smiles, fragment_type):
    variants = [
        {
            "variant_name": "strict_input",
            "variant_smiles": smiles,
            "stereo_removed": False,
        }
    ]
    variants.append(
        {
            "variant_name": "nostereo",
            "variant_smiles": _prepare_nostereo_smiles(smiles),
            "stereo_removed": True,
        }
    )
    return variants


def _embed_with_fallbacks(smiles, fragment_type, seed):
    attempt_logs = []
    last_error = None

    for variant in _build_variant_specs(smiles, fragment_type):
        base_mol, embed_mol, used_dummy_fallback = _build_embed_molecule(variant["variant_smiles"])
        for candidate in _iter_embed_param_candidates(seed, fragment_type):
            probe = Chem.Mol(embed_mol)
            params = candidate["params"]
            attempt_log = {
                "variant_name": variant["variant_name"],
                "variant_smiles": variant["variant_smiles"],
                "stereo_removed": bool(variant["stereo_removed"]),
                "embed_method": candidate["embed_method"],
                "chirality_mode": candidate["chirality_mode"],
                "used_dummy_fallback": bool(used_dummy_fallback),
                "status": None,
                "failure_counts": None,
                "exception": None,
            }
            attempt_logs.append(attempt_log)
            try:
                status = AllChem.EmbedMolecule(probe, params)
                attempt_log["status"] = int(status)
                attempt_log["failure_counts"] = _serialize_failure_counts(params)
            except Exception as exc:
                last_error = exc
                attempt_log["status"] = "exception"
                attempt_log["exception"] = str(exc)
                continue

            if status == 0:
                optimize_method, optimize_status = _optimize_embedded_molecule(probe)
                return {
                    "base_mol": base_mol,
                    "embedded_mol": probe,
                    "embed_method": candidate["embed_method"],
                    "optimize_method": optimize_method,
                    "optimize_status": optimize_status,
                    "used_dummy_fallback": used_dummy_fallback,
                    "stereo_removed": bool(variant["stereo_removed"]),
                    "chirality_mode": candidate["chirality_mode"],
                    "attempt_logs": attempt_logs,
                }

    if last_error is not None:
        raise ValueError(str(last_error))
    raise ValueError("RDKit embedding failed for all parameter candidates")


def _build_success_record(
    smiles,
    canonical_smiles,
    fragment_type,
    molregno,
    num_atoms,
    coords,
    embed_method,
    optimize_method,
    optimize_status,
    seed,
    version,
    used_dummy_fallback,
    stereo_removed,
    chirality_mode,
    attempt_logs,
):
    message = "3D conformer generated successfully"
    if used_dummy_fallback:
        message += " with dummy-atom compatibility replacement"
    if stereo_removed:
        message += " after stereo removal fallback"
    return {
        "success": True,
        "original_smiles": smiles,
        "canonical_smiles": canonical_smiles,
        "fragment_type": fragment_type,
        "molregno": molregno,
        "num_atoms": int(num_atoms),
        "coords_3d": coords,
        "embed_method": embed_method,
        "optimize_method": optimize_method,
        "optimize_status": optimize_status,
        "conformer_seed": int(seed),
        "conformer_version": version,
        "used_dummy_fallback": bool(used_dummy_fallback),
        "stereo_removed": bool(stereo_removed),
        "chirality_mode": chirality_mode,
        "attempt_logs": attempt_logs,
        "message": message,
    }


def _build_failure_record(
    smiles,
    canonical_smiles,
    fragment_type,
    molregno,
    seed,
    version,
    message,
    attempt_logs,
    used_dummy_fallback=False,
    stereo_removed=False,
    chirality_mode="unknown",
):
    return {
        "success": False,
        "original_smiles": smiles,
        "canonical_smiles": canonical_smiles,
        "fragment_type": fragment_type,
        "molregno": molregno,
        "num_atoms": None,
        "coords_3d": None,
        "embed_method": "NONE",
        "optimize_method": "NONE",
        "optimize_status": "NONE",
        "conformer_seed": int(seed),
        "conformer_version": version,
        "used_dummy_fallback": bool(used_dummy_fallback),
        "stereo_removed": bool(stereo_removed),
        "chirality_mode": chirality_mode,
        "attempt_logs": attempt_logs,
        "message": message,
    }


def ensure_cached_conformer(smiles, fragment_type, args, molregno=None, strict_failure=True):
    settings = _get_cache_settings(args)
    fragment_type = _normalize_fragment_type(fragment_type)
    canonical_smiles = canonicalize_smiles(smiles)
    cache_path = _cache_record_path(
        settings["cache_dir"],
        fragment_type,
        canonical_smiles,
        settings["version"],
        settings["seed"],
    )
    log_prefix = (
        f"[3D][{fragment_type}]"
        f"[seed={settings['seed']}]"
        f"[version={settings['version']}]"
    )

    if os.path.exists(cache_path) and not settings["rebuild"]:
        try:
            record = dict(_read_cache_record(cache_path))
        except (ValueError, OSError, zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
            _read_cache_record.cache_clear()
            _safe_remove_corrupted_cache(cache_path)
            print(
                f"{log_prefix} corrupted cache removed | path={cache_path} | "
                f"smiles={smiles} | reason={exc}",
                flush=True,
            )
        else:
            if record["coords_3d"] is not None:
                record["coords_3d"] = np.array(record["coords_3d"], dtype=np.float32)
            if fragment_type == "molecule" and strict_failure and not record["success"]:
                raise ValueError(
                    f"{log_prefix} cached conformer failure | smiles={smiles} "
                    f"canonical={canonical_smiles} molregno={molregno} "
                    f"path={cache_path} reason={record['message']}"
                )
            return record

    try:
        embed_result = _embed_with_fallbacks(smiles, fragment_type, settings["seed"])
        base_mol = embed_result["base_mol"]
        embedded = embed_result["embedded_mol"]
        embed_no_h = Chem.RemoveHs(embedded)
        if embed_no_h.GetNumAtoms() != base_mol.GetNumAtoms():
            raise ValueError(f"3D coordinate atom count mismatch for SMILES: {smiles}")

        conf = embed_no_h.GetConformer()
        coords = np.array(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
             for i in range(embed_no_h.GetNumAtoms())],
            dtype=np.float32,
        )
        record = _build_success_record(
            smiles=smiles,
            canonical_smiles=canonical_smiles,
            fragment_type=fragment_type,
            molregno=molregno,
            num_atoms=embed_no_h.GetNumAtoms(),
            coords=coords,
            embed_method=embed_result["embed_method"],
            optimize_method=embed_result["optimize_method"],
            optimize_status=embed_result["optimize_status"],
            seed=settings["seed"],
            version=settings["version"],
            used_dummy_fallback=embed_result["used_dummy_fallback"],
            stereo_removed=embed_result["stereo_removed"],
            chirality_mode=embed_result["chirality_mode"],
            attempt_logs=embed_result["attempt_logs"],
        )
    except Exception as exc:
        failure_message = str(exc)
        if fragment_type != "molecule":
            failure_message = f"Fragment 3D generation failed: {failure_message}"
        attempt_logs = embed_result["attempt_logs"] if "embed_result" in locals() else []
        record = _build_failure_record(
            smiles=smiles,
            canonical_smiles=canonical_smiles,
            fragment_type=fragment_type,
            molregno=molregno,
            seed=settings["seed"],
            version=settings["version"],
            message=failure_message,
            attempt_logs=attempt_logs,
        )

    _read_cache_record.cache_clear()
    _write_cache_record(cache_path, record)

    if fragment_type == "molecule" and strict_failure and not record["success"]:
        raise ValueError(
            f"{log_prefix} conformer generation failed | smiles={smiles} "
            f"canonical={canonical_smiles} molregno={molregno} "
            f"path={cache_path} reason={record['message']}"
        )
    return record


def load_cached_coordinates(smiles, fragment_type, args):
    settings = _get_cache_settings(args)
    fragment_type = _normalize_fragment_type(fragment_type)
    canonical_smiles = canonicalize_smiles(smiles)
    cache_path = _cache_record_path(
        settings["cache_dir"],
        fragment_type,
        canonical_smiles,
        settings["version"],
        settings["seed"],
    )

    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"[3D][{fragment_type}] cache miss | smiles={smiles} "
            f"canonical={canonical_smiles} path={cache_path}. "
            "Run preprocessing before training."
        )

    try:
        record = _read_cache_record(cache_path)
    except (ValueError, OSError, zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"[3D][{fragment_type}] corrupted cache record | smiles={smiles} "
            f"canonical={canonical_smiles} path={cache_path} reason={exc}"
        ) from exc
    if not record["success"]:
        raise ValueError(
            f"[3D][{fragment_type}] cached record marked as failed | "
            f"smiles={smiles} canonical={canonical_smiles} "
            f"path={cache_path} reason={record['message']}"
        )
    return np.array(record["coords_3d"], dtype=np.float32)
