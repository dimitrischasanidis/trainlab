"""trainlab: hold the architecture fixed, make the training procedure the variable."""
from .budget import FORWARD_COST, Budget
from .model import ModelConfig, TinyTransformer, build_model, num_parameters
from .planted import exhaustive_check, fourier_solution, full_table
from .recipe import Recipe, sample_recipes
from .search import SearchResult, halving_budget, successive_halving
from .tasks import Task, full_table_task, modular_arithmetic
from .trainer import Trainer

__version__ = "0.1.0"

__all__ = [
    "FORWARD_COST",
    "Budget",
    "ModelConfig",
    "TinyTransformer",
    "build_model",
    "num_parameters",
    "exhaustive_check",
    "fourier_solution",
    "full_table",
    "Recipe",
    "sample_recipes",
    "SearchResult",
    "halving_budget",
    "successive_halving",
    "Task",
    "modular_arithmetic",
    "full_table_task",
    "Trainer",
]
