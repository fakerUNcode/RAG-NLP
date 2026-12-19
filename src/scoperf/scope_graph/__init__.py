"""Domain-agnostic Conditional Scope Graph parsers and neural training utilities."""

from .parser import NeuralScopeGraphParser, PrototypeScopeGraphParser
from .prototypes import (
    NLI_ROLE_HYPOTHESES,
    ROLE_PROTOTYPES,
    StructuralGeometry,
    build_context_window_text,
    extract_cross_ref_keys,
    extract_section_keys,
    extract_structural_geometry,
)
from .trainer import EdgeTrainingExample, ScopeParserTrainer, ScopeTrainingExample

__all__ = [
    "PrototypeScopeGraphParser",
    "NeuralScopeGraphParser",
    "ROLE_PROTOTYPES",
    "NLI_ROLE_HYPOTHESES",
    "StructuralGeometry",
    "build_context_window_text",
    "extract_section_keys",
    "extract_cross_ref_keys",
    "extract_structural_geometry",
    "ScopeTrainingExample",
    "EdgeTrainingExample",
    "ScopeParserTrainer",
]
