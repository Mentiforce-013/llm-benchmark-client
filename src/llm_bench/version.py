"""
Central version identifiers for the project and all persisted artifacts.

Bump SCHEMA_VERSION when you change CSV/JSON shapes or filenames.
Bump PROJECT_VERSION for user-visible releases (semantic-ish, but flexible).
"""

from __future__ import annotations

# Project/package version (what you publish/announce).
PROJECT_VERSION: str = "0.1.0"

# Artifact schema version — governs shapes of CSV/JSON/MD outputs & filenames.
# Start at 1.0.0; bump minor when adding backward-compatible columns/fields;
# bump major on breaking changes (rename/remove columns, new filenames, etc).
SCHEMA_VERSION: str = "2.0.0"

__all__ = ["PROJECT_VERSION", "SCHEMA_VERSION"]
