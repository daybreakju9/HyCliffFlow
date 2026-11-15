import random
import numpy as np
import torch

def set_seed(seed, deterministic=True):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32); np.random.seed(seed); random.seed(seed)

def seeded_generator(seed):
    generator = torch.Generator(); generator.manual_seed(seed); return generator
