"""ElectroSoft — Python port of the FES finite-element solver."""

from . import constants
from . import mesh
from . import core
from . import post

__all__ = ["constants", "core", "mesh", "post"]

__copyright__ = "Copyright (c) 2008-2026 Laurent Ntibarikure"
__license__ = "AGPL-3.0-only"
