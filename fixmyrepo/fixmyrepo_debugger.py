"""
Autonomous Debug Loop for USalign - Modal Sandbox Edition.

Uses Claude Agent SDK to automatically fix errors until prediction succeeds.

┌─────────────────────────────────────────────────────────────────────────────┐
│ TWO-LEVEL ERROR HANDLING:                                                    │
│ 1. Runtime errors (code bugs) → Claude fixes code → re-run in same sandbox  │
│ 2. Environment errors (CANNOT_FIX) → Claude fixes THIS file → full rebuild  │
└─────────────────────────────────────────────────────────────────────────────┘

Usage:
    uv run python fixmyrepo_debugger.py structure1.pdb structure2.pdb

Requirements:
    uv add modal claude-agent-sdk
"""

import modal
import asyncio
import argparse
import sys
import subprocess
import shlex
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, Optional, List

from claude_agent_sdk import ClaudeSDKClient, ClaudeAgentOptions, ResultMessage, AssistantMessage, TextBlock

# CONFIGURATION - Auto-generated from repository analysis

APP_NAME = "usalign-autonomous"
REPO_NAME = "USalign"

WORKING_DIR = "/root"

# Fixed output directory - all outputs go here, then copied to local fixmyrepo/outputs/
OUTPUT_DIR = "/root/fixmyrepo_outputs"
MAX_RETRIES = 10

# GPU configuration
GPU_REQUIRED = False  # Set to False for CPU-only repos

# Timeout configuration (in seconds)
SANDBOX_TIMEOUT_MINUTES = 60  # Default: 60
PREDICTION_TIMEOUT_SECONDS = 1800  # Default: 1800

# Checkpoint configuration
CHECKPOINT_URL = None
CHECKPOINT_NAMES = []  # Valid checkpoint options
DEFAULT_CHECKPOINT = ""
CHECKPOINT_EXTENSION = ""  # e.g., ".ckpt", ".pt", ".pth", or ""
CHECKPOINT_AUTO_DOWNLOAD = False  # True if framework downloads weights automatically (ColabFold, HuggingFace, etc.)

# File sync configuration
EXCLUDE_PATTERNS = [".git", "__pycache__", "*.pyc", ".DS_Store", "venv", ".venv"]
SYNC_PATTERNS = ["**/*.py", "*.yaml", "*.toml", "**/*.cpp", "**/*.h", "Makefile", "**/*.pdb", "**/*.cif", "**/*.txt"]

# Optional parameters (set to None if not used by this repo)
HAS_N_SAMPLES = False  # Whether the model accepts n_samples parameter

# SETUP METHOD CONFIGURATION (NEW - handles diverse repo patterns)
# Setup method determines how the environment is built:
#   - docker: Use pre-built Docker image (FASTEST & PREFERRED - use when docker_image is set)
#   - deprecated: Repo is deprecated, error with redirect
#   - external_docs: Setup info at external URL
#   - setup_script: Run setup.sh or install.sh
#   - conda_env_yaml: Use environment.yaml file
#   - conda_requirements: conda create + pip install -r requirements.txt
#   - pip_install: Simple pip install

SETUP_METHOD = "setup_script"

SETUP_SCRIPT = "make"

# Optional: Command to install repo itself (e.g., "pip install -e .[cuda]")
# Use --no-deps for conda setups to avoid pyproject.toml dependency conflicts
REPO_INSTALL_CMD = None  # None or "pip install --no-deps -e ."

# Optional: Command to download checkpoints
CHECKPOINT_DOWNLOAD_CMD = None  # None or "bash get_model_params.sh ./model_params"

# Optional: Special pip commands with flags (e.g., PyTorch Geometric)
# For PyG packages: use --only-binary :all: to force pre-built wheels and avoid build failures
# Example: "uv pip install --only-binary :all: torch-scatter -f https://data.pyg.org/whl/torch-1.12.1+cu113.html"
SPECIAL_PIP_COMMANDS = []  # [] - only add if repo actually requires these packages

# Conda packages that uv/pip MUST NOT upgrade (prevents ABI conflicts)
# These will be pinned via --constraint when running uv pip install
CONDA_PROTECTED = []  # e.g., ["torch", "numpy", "scipy"]

# ─── Legacy/Fallback Configuration ───
# These are used when SETUP_METHOD is conda_requirements or pip_install

USE_PREBUILT_IMAGE = False
DOCKER_IMAGE = None

# Conda packages (scientific/compiled - need conda for prebuilt binaries)
CONDA_PACKAGES = []

# Pip packages (installed via uv for speed)
PIP_PACKAGES = []

# Conda channels
CONDA_CHANNELS = ""

# PREDICTION COMMAND TEMPLATE
# NOTE ON TEMPLATE SYNTAX:
#   - {{PREDICTION_CMD}} is a Jinja2 variable (replaced during template rendering)
#   - The PREDICTION_CMD VALUE contains Python format strings like {protein}, {checkpoint}
#   - These Python format strings are filled at RUNTIME by run_prediction()
# Example: If PREDICTION_CMD = "python run.py --input {protein} --ckpt {checkpoint}"
#   - Jinja2 replaces {{PREDICTION_CMD}} with the literal string
#   - At runtime, .format(protein="/path/to/file", checkpoint="/path/to/ckpt") fills values
# Checkpoint placeholders available at runtime:
#   - {checkpoint} → Full path (e.g., "/root/weights/v_48_020.pt")
#   - {checkpoint_name} → Just the name/stem (e.g., "v_48_020")
# Use {checkpoint_name} for repos where the script builds the path internally
# OUTPUT ENABLE FLAGS:
#   - Some outputs require CLI flags to be enabled (e.g., --save_score 1)
#   - These are collected from OUTPUTS[].enable_flag and appended to the command
#   - Empty enable_flags are skipped (output is always produced)
PREDICTION_CMD = """USalign {structure1} {structure2}"""

# Base command for programmatic construction (used by _build_command)
# This contains the script path without any placeholders - args are added programmatically
PREDICTION_CMD_BASE = """USalign"""

# Input definitions at runtime (for _build_command to handle bool flags correctly)
# Each input specifies: name, flag, input_type ("file", "directory", "value", "bool"), default
INPUTS = [
  {
    "name": "structure1",
    "flag": "",
    "description": "First structure file (PDB or mmCIF format)",
    "extension": ".pdb",
    "required": True,
    "remote_path": "/root/structure1.pdb",
    "input_type": "file",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "structure2",
    "flag": "",
    "description": "Second structure file (PDB or mmCIF format)",
    "extension": ".pdb",
    "required": True,
    "remote_path": "/root/structure2.pdb",
    "input_type": "file",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "mol",
    "flag": "-mol",
    "description": "Type of molecule(s) to align: auto, prot, RNA",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": "auto",
    "is_output": False,
    "source": "local"
  },
  {
    "name": "mm",
    "flag": "-mm",
    "description": "Multimeric alignment option (0-6)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": 0,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "ter",
    "flag": "-ter",
    "description": "Number of chains to align (0-3)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": 2,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "TMscore",
    "flag": "-TMscore",
    "description": "TM-score superposition mode (0-7)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": 0,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "byresi",
    "flag": "-byresi",
    "description": "TM-score superposition mode (same as -TMscore)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": 0,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "I",
    "flag": "-I",
    "description": "Use final alignment specified by FASTA file",
    "extension": ".txt",
    "required": False,
    "remote_path": "/root/align.txt",
    "input_type": "file",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "i",
    "flag": "-i",
    "description": "Use alignment as initial alignment (FASTA format)",
    "extension": ".txt",
    "required": False,
    "remote_path": "/root/align.txt",
    "input_type": "file",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "m",
    "flag": "-m",
    "description": "Output rotation matrix file path",
    "extension": ".txt",
    "required": False,
    "remote_path": "/root/matrix.txt",
    "input_type": "file",
    "default": None,
    "is_output": True,
    "source": "local"
  },
  {
    "name": "d",
    "flag": "-d",
    "description": "TM-score scaled by assigned d0 (e.g., 3.5 for MaxSub)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "u",
    "flag": "-u",
    "description": "TM-score normalized by assigned length",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "L",
    "flag": "-L",
    "description": "TM-score normalized by assigned length (same as -u)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "o",
    "flag": "-o",
    "description": "Output prefix for superposed structure files",
    "extension": "",
    "required": False,
    "remote_path": "/root/sup",
    "input_type": "value",
    "default": None,
    "is_output": True,
    "source": "local"
  },
  {
    "name": "rasmol",
    "flag": "-rasmol",
    "description": "Output prefix for RasMol viewing files",
    "extension": "",
    "required": False,
    "remote_path": "/root/sup",
    "input_type": "value",
    "default": None,
    "is_output": True,
    "source": "local"
  },
  {
    "name": "chimerax",
    "flag": "-chimerax",
    "description": "Output prefix for ChimeraX viewing files",
    "extension": "",
    "required": False,
    "remote_path": "/root/sup",
    "input_type": "value",
    "default": None,
    "is_output": True,
    "source": "local"
  },
  {
    "name": "do",
    "flag": "-do",
    "description": "Output distance of aligned residue pairs",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "bool",
    "default": False,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "a",
    "flag": "-a",
    "description": "TM-score normalized by average length (T/F)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": "F",
    "is_output": False,
    "source": "local"
  },
  {
    "name": "fast",
    "flag": "-fast",
    "description": "Fast but slightly inaccurate alignment",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "bool",
    "default": False,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "se",
    "flag": "-se",
    "description": "Do not perform superposition",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "bool",
    "default": False,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "v",
    "flag": "-v",
    "description": "Print version of US-align",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "bool",
    "default": False,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "seq",
    "flag": "-seq",
    "description": "Sequence dependent alignment (same as -byresi 5)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "bool",
    "default": False,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "cp",
    "flag": "-cp",
    "description": "Circular permutation alignment",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "bool",
    "default": False,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "dir",
    "flag": "-dir",
    "description": "All-against-all alignment in directory",
    "extension": "",
    "required": False,
    "remote_path": "/root/chains/",
    "input_type": "directory",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "dir1",
    "flag": "-dir1",
    "description": "Search directory for structure1 list",
    "extension": "",
    "required": False,
    "remote_path": "/root/chains1/",
    "input_type": "directory",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "dir2",
    "flag": "-dir2",
    "description": "Search directory for structure2 list",
    "extension": "",
    "required": False,
    "remote_path": "/root/chains2/",
    "input_type": "directory",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "suffix",
    "flag": "-suffix",
    "description": "File suffix for -dir1/-dir2 files",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": "",
    "is_output": False,
    "source": "local"
  },
  {
    "name": "atom",
    "flag": "-atom",
    "description": "4-character atom name for residue representation",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": " CA ",
    "is_output": False,
    "source": "local"
  },
  {
    "name": "split",
    "flag": "-split",
    "description": "Split PDB into chains mode (0-2)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": 2,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "outfmt",
    "flag": "-outfmt",
    "description": "Output format (-1, 0, 1, 2)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": 0,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "TMcut",
    "flag": "-TMcut",
    "description": "TM-score cutoff threshold",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": -1,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "mirror",
    "flag": "-mirror",
    "description": "Align mirror image of structure (0-1)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": 0,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "het",
    "flag": "-het",
    "description": "Align HETATM residues (0-2)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": 0,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "full",
    "flag": "-full",
    "description": "Show full pairwise alignment for -mm 2 or 4 (T/F)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": "F",
    "is_output": False,
    "source": "local"
  },
  {
    "name": "infmt1",
    "flag": "-infmt1",
    "description": "Input format for structure1 (-1, 0, 1, 3)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": -1,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "infmt2",
    "flag": "-infmt2",
    "description": "Input format for structure2 (-1, 0, 1, 3)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": -1,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "chainmap",
    "flag": "-chainmap",
    "description": "Chain mapping file for -mm 1",
    "extension": ".txt",
    "required": False,
    "remote_path": "/root/chainmap.txt",
    "input_type": "file",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "chain1",
    "flag": "-chain1",
    "description": "Chains to parse in structure1 (comma-separated)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "chain2",
    "flag": "-chain2",
    "description": "Chains to parse in structure2 (comma-separated)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "model1",
    "flag": "-model1",
    "description": "Models to parse in structure1 (comma-separated)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": None,
    "is_output": False,
    "source": "local"
  },
  {
    "name": "model2",
    "flag": "-model2",
    "description": "Models to parse in structure2 (comma-separated)",
    "extension": "",
    "required": False,
    "remote_path": "",
    "input_type": "value",
    "default": None,
    "is_output": False,
    "source": "local"
  }
]

# Repository-specific notes for Claude (helps Claude understand repo quirks)
REPO_NOTES = """USalign is a native C++ binary compiled from source. No Python environment needed.
Supports PDB and mmCIF formats for structure alignment. Many optional flags for customization.
Outputs are written to stdout unless output flags (-m, -o, -rasmol, -chimerax) are specified."""

# Execution strategy from README analysis (full text, not parsed)
# Contains setup flow, environment activation, special considerations, GitHub deps
EXECUTION_STRATEGY = """
STRATEGY: US-align

SUMMARY: Universal structure alignment tool for proteins and nucleic acids

SETUP FLOW:
1. Compile from source - make
   OR
2. Install via package manager - conda install -c bioconda usalign
   OR
3. Build Docker image - docker build -t usalign .
4. Run Docker container - docker run -it usalign

ENV ACTIVATION: none required

PREDICTION PATTERN: ./USalign structure1.pdb structure2.pdb [options]

SPECIAL CONSIDERATIONS:
- Native binary (C++) - no Python environment needed
- Supports compressed files (.gz, .bz2) on Linux/Mac/WSL2 if gunzip available
- Windows native build cannot parse compressed files (lacks POSIX support)
- Can align single pairs or batch process directories with -dir option
- Multiple output formats via -outfmt flag
- PyMOL plugin available for interactive visualization (requires pymol and USalign in PATH)
- Alternative executables: TMalign, TMscore, MMalign, qTMclust (built with same make command)
- Supports both PDB and PDBx/mmCIF formats
- Static compilation recommended for Linux (use -static flag), forbidden on Mac OS

WORKING DIR: repo root

GITHUB DEPENDENCIES:
None - standalone C++ tool with no external dependencies beyond standard C++ libraries
"""

# TIERED PACKAGE CONFIGURATION (for optimized Modal image caching)
# FOUNDATION: Heavy packages (CUDA, C extensions) - cached forever
# STABLE: Repo frameworks - cached, occasionally updated
# RUNTIME: Light packages - installed at startup, NO REBUILD needed

FOUNDATION_PACKAGES = []  # From modal_config.json (default: [])
STABLE_PACKAGES = []          # From modal_config.json (default: [])

# Runtime packages are stored on Modal Volume (survives sandbox restarts)
RUNTIME_PACKAGES_PATH = "/mnt/data/runtime_packages.json"

# Foundation packages that require NEEDS_REBUILD (not runtime installable)
# DEFINED AT MODULE LEVEL for access by fix_error_with_claude()
# NOTE: Packages with "# GPU" comment require gpu=GPU_TYPE param during install
FOUNDATION_SET = frozenset({
    "torch", "pytorch", "jax", "jaxlib", "tensorflow",
    "rdkit", "openmm", "openbabel", "pyrosetta",
    "flash-attn", "flash_attn", "apex", "deepspeed", "triton", "xformers",  # GPU
    "bitsandbytes",  # GPU
})

# CACHE ENVIRONMENT VARIABLES (shared across all SETUP_METHOD branches)
# Use repo-specific subdirectory to avoid volume mount conflicts
CACHE_ENV_VARS = {
    "HF_HOME": f"/mnt/cache/{APP_NAME}/huggingface",
    "TORCH_HOME": f"/mnt/cache/{APP_NAME}/torch",
    "XDG_CACHE_HOME": f"/mnt/cache/{APP_NAME}",
    "PIP_CACHE_DIR": f"/mnt/cache/{APP_NAME}/pip",
    "UV_CACHE_DIR": f"/mnt/cache/{APP_NAME}/uv",  # uv has its own cache (preferred installer)
    "TRANSFORMERS_CACHE": f"/mnt/cache/{APP_NAME}/huggingface",  # Some libs use this
    "HF_DATASETS_CACHE": f"/mnt/cache/{APP_NAME}/huggingface/datasets",
    "HUGGINGFACE_HUB_CACHE": f"/mnt/cache/{APP_NAME}/huggingface/hub",
}

# CLI MANIFEST (backup for automated arg parsing)
# This JSON defines the CLI structure. Used as fallback if --help parsing fails.
# Format: Single-line JSON comment for safe parsing with json.loads()
# FIXMYREPO_CLI: {"positional_args": ["structure1", "structure2"], "flag_args": {"mol": "-mol", "mm": "-mm", "ter": "-ter", "TMscore": "-TMscore", "byresi": "-byresi", "I": "-I", "i": "-i", "m": "-m", "d": "-d", "u": "-u", "L": "-L", "o": "-o", "rasmol": "-rasmol", "chimerax": "-chimerax", "do": "-do", "a": "-a", "fast": "-fast", "se": "-se", "v": "-v", "seq": "-seq", "cp": "-cp", "dir": "-dir", "dir1": "-dir1", "dir2": "-dir2", "suffix": "-suffix", "atom": "-atom", "split": "-split", "outfmt": "-outfmt", "TMcut": "-TMcut", "mirror": "-mirror", "het": "-het", "full": "-full", "infmt1": "-infmt1", "infmt2": "-infmt2", "chainmap": "-chainmap", "chain1": "-chain1", "chain2": "-chain2", "model1": "-model1", "model2": "-model2"}, "defaults": {"checkpoint": "", "output": "alignment_results.txt"}}

# DATA STRUCTURES

@dataclass
class PredictionResult:
    """Result of a prediction run."""
    success: bool
    stdout: str
    stderr: str
    returncode: int

@dataclass
class InputFile:
    """Definition of an input file."""
    name: str
    local_path: Path
    remote_path: str

# MODAL SANDBOX MANAGER

class ModalSandboxManager:
    """
    Manages a long-lived Modal sandbox for iterative debugging.

    Key features:
    - Keeps sandbox alive between prediction attempts (no rebuild per retry)
    - Syncs local code changes into running sandbox
    - Handles checkpoint downloading and caching
    - Supports both pre-built Docker images and from-scratch builds
    """

    def __init__(self):
        self.app = modal.App.lookup(APP_NAME, create_if_missing=True)
        self.local_dir = Path(__file__).parent.parent.resolve()  # Go up from fixmyrepo/ to repo root
        self.sandbox = None
        self.python_cmd = None  # Detected after sandbox creation by _detect_python()
        self._synced_hashes: dict[str, str] = {}
        # For discovery-based output download
        self._last_remote_inputs: Dict[str, str] = {}
        self._last_output_name: str = ""
        # For checkpoint-derived inputs: path to extracted checkpoint archive
        self._checkpoint_extract_path: str = ""
        self._populate_initial_hashes()  # Pre-populate so sync only uploads edited files
        self._build_image()
        # Use Volumes v2 for better performance (no 500K file limit, faster commits/reloads)
        # Checkpoint volume: per-repo model weights (persists across retries)
        self.volume = modal.Volume.from_name(f"{APP_NAME}-data", create_if_missing=True, version=2)
        # Shared cache volume: HuggingFace/torch weights (persists across ALL repos)
        self.cache_volume = modal.Volume.from_name("fixmyrepo-cache", create_if_missing=True, version=2)

    def _populate_initial_hashes(self):
        import hashlib
        # Exclude fixmyrepo/ - debugger runs locally, not in sandbox (no need to sync)
        SYNC_EXCLUDE_DIRS = {'.venv', 'venv', '.git', '__pycache__', '.pytest_cache',
                            'node_modules', '.mypy_cache', '.tox', 'dist', 'build',
                            '.eggs', 'site-packages', 'fixmyrepo'}
        for pattern in SYNC_PATTERNS:
            for local_path in self.local_dir.glob(pattern):
                if local_path.is_file():
                    rel_path = local_path.relative_to(self.local_dir)
                    if any(ex in rel_path.parts for ex in SYNC_EXCLUDE_DIRS):
                        continue
                    self._synced_hashes[str(rel_path)] = hashlib.md5(local_path.read_bytes()).hexdigest()

    def _build_image(self):


        # ─── SETUP SCRIPT MODE ───
        # Run the repo's own setup.sh or install.sh
        # IMAGE CACHING OPTIMIZATION (Jan 2026)
        # We exclude fixmyrepo/ from the base image build so that debugger edits
        # don't invalidate the cached conda/pip environment (10+ min build).
        # The debugger file is added as a MOUNT layer at the end of _build_image(),
        # which doesn't trigger cache invalidation.
        # If repo code changes, cache is invalidated → full rebuild (expected behavior).
        print(f"Using setup script: {SETUP_SCRIPT}")
        self.image = (
            modal.Image.debian_slim()
            .apt_install("curl", "ca-certificates", "git", "wget", "bzip2", "build-essential")
            .run_commands(
                "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr bin/micromamba",
                "micromamba shell init -s bash --root-prefix /opt/conda",
                "mkdir -p /opt/conda/bin",
                # Create activate shim
                'echo "#!/bin/bash" > /opt/conda/bin/activate',
                r'echo "eval \"\`/usr/bin/micromamba shell hook --shell bash\`\"" >> /opt/conda/bin/activate',
                r'echo "if [ -n \"\$1\" ]; then micromamba activate \"\`basename \"\$1\"\`\" ; fi" >> /opt/conda/bin/activate',
                "chmod +x /opt/conda/bin/activate",
                # Create conda wrapper (many setup scripts expect 'conda' command)
                'echo "#!/bin/bash" > /opt/conda/bin/conda',
                r'echo "if [ \"\$1\" = \"info\" ] && [ \"\$2\" = \"--base\" ]; then echo /opt/conda; exit 0; fi" >> /opt/conda/bin/conda',
                r'echo "exec micromamba \"\$@\"" >> /opt/conda/bin/conda',
                "chmod +x /opt/conda/bin/conda",
                "curl -LsSf https://astral.sh/uv/install.sh | sh",
            )
            .env({
                "MAMBA_ROOT_PREFIX": "/opt/conda",
                "PATH": "/root:/opt/conda/bin:/root/.local/bin:$PATH",
                # NOTE: CACHE_ENV_VARS intentionally NOT set here - set at runtime via env_prefix
            })
            # copy=True required because run_commands follows and needs access to the setup script
            # EXCLUDE fixmyrepo/ so debugger edits don't invalidate base image cache
            .add_local_dir(
                str(self.local_dir),
                WORKING_DIR,
                ignore=EXCLUDE_PATTERNS + ["fixmyrepo", "fixmyrepo/"],
                copy=True,
            )
            .run_commands(
                # Create fixmyrepo directory (debugger will be mounted here)
                f"mkdir -p {WORKING_DIR}/fixmyrepo",
                # Build the project with make
                f"cd {WORKING_DIR} && make",
            )
        )



        # DEBUGGER MOUNT LAYER (Jan 2026 - Image Caching Optimization)
        # Add debugger file as a MOUNT layer (copy=False by default).
        # This is CRITICAL for caching: mount layers don't invalidate parent image cache.
        # When Claude edits the debugger, only this mount changes - no rebuild needed!
        # NOTE: Modal requires mount layers to be LAST in the image chain.
        # No run_commands() can follow add_local_file(copy=False).
        debugger_path = Path(__file__)
        self.image = self.image.add_local_file(
            str(debugger_path),
            f"{WORKING_DIR}/fixmyrepo/fixmyrepo_debugger.py",
        )

    # PRE-FLIGHT VERIFICATION (Dec 2025)
    # These methods detect the working Python command and verify the environment
    # after sandbox creation. This prevents "executable 'python' not found" errors
    # that fell through the cracks between meta-loop and internal debug loop.

    def _detect_python(self) -> str:
        repo_env_name = REPO_NAME.lower().replace("-", "_").replace(" ", "_")

        # Single comprehensive bash script - ONE exec call instead of many
        # Use regular string + .format() to avoid f-string escaping hell with bash syntax
        # NOTE: Use double-quotes (3x) not single-quotes (3x) - this code is inside CODE_TEMPLATE
        detection_script = """
#!/bin/bash
# Python detection script - tests all candidates in one execution

# Static candidates (common paths)
CANDIDATES=(
    "python3"
    "python"
    "/usr/bin/python3"
    "/usr/bin/python"
    "/opt/conda/bin/python"
    "/opt/conda/bin/python3"
    "/opt/conda/envs/{app_name}/bin/python"
    "/opt/conda/envs/{env_name}/bin/python"
    "/opt/miniconda3/bin/python"
    "/root/.local/bin/python3"
    "/root/.local/bin/python"
)

# Add MAMBA_ROOT_PREFIX paths if set
if [ -n "$MAMBA_ROOT_PREFIX" ]; then
    CANDIDATES+=(
        "$MAMBA_ROOT_PREFIX/envs/{env_name}/bin/python"
        "$MAMBA_ROOT_PREFIX/envs/{app_name}/bin/python"
        "$MAMBA_ROOT_PREFIX/bin/python"
    )
fi

# Discover user micromamba/conda environments
for env_dir in /home/*/micromamba/envs/*/bin /home/*/conda/envs/*/bin; do
    if [ -d "$env_dir" ]; then
        CANDIDATES+=("$env_dir/python" "$env_dir/python3")
    fi
done

# Discover via find (limit to 10 results for speed)
while IFS= read -r found_python; do
    [ -n "$found_python" ] && CANDIDATES+=("$found_python")
done < <(find /home /opt /root -maxdepth 6 -name 'python3' -o -name 'python' 2>/dev/null | grep -E 'bin/python3?$' | head -10)

# Test each candidate
for cmd in "${{CANDIDATES[@]}}"; do
    if [ -x "$cmd" ] || command -v "$cmd" &>/dev/null; then
        if version=$("$cmd" --version 2>&1) && [ $? -eq 0 ]; then
            echo "FOUND:$cmd:$version"
            exit 0
        fi
    fi
done

# Try micromamba run wrapper as last resort
for mamba_env in "{app_name}" "{env_name}"; do
    if version=$(micromamba run -n "$mamba_env" python --version 2>&1) && [ $? -eq 0 ]; then
        echo "FOUND:micromamba run -n $mamba_env python:$version"
        exit 0
    fi
done

# Also try any discovered micromamba environments
if command -v micromamba &>/dev/null; then
    while IFS= read -r discovered_env; do
        [ -z "$discovered_env" ] && continue
        if version=$(micromamba run -n "$discovered_env" python --version 2>&1) && [ $? -eq 0 ]; then
            echo "FOUND:micromamba run -n $discovered_env python:$version"
            exit 0
        fi
    done < <(micromamba env list 2>/dev/null | grep -E '^[a-zA-Z]' | awk '{{print $1}}')
fi

echo "NOT_FOUND"
exit 1
""".format(app_name=APP_NAME, env_name=repo_env_name)

        print("Running Python detection (single exec call)...")

        try:
            p = self.sandbox.exec("bash", "-c", detection_script)
            stdout = p.stdout.read().strip()
            stderr = p.stderr.read().strip()
            p.wait()

            if stdout.startswith("FOUND:"):
                parts = stdout.split(":", 2)
                cmd = parts[1]
                version = parts[2] if len(parts) > 2 else "unknown"
                print(f"Detected Python: {cmd} ({version})")
                self.python_cmd = cmd
                return cmd

            # If we get here, no Python was found
            print(f"Detection output: {stdout}")
            if stderr:
                print(f"Detection stderr: {stderr}")

        except Exception as e:
            print(f"Detection script error: {e}")

        raise RuntimeError(
            f"INFRASTRUCTURE_ERROR: No Python executable found in sandbox. "
            f"The detection script tested common paths, MAMBA_ROOT_PREFIX, "
            f"/home/*/micromamba/envs/*, and micromamba run wrappers. "
            f"Check that the Docker image has Python installed."
        )

    def _verify_environment(self) -> None:
        # Test basic Python functionality
        test_script = "import sys, os; print(f'Python {sys.version_info.major}.{sys.version_info.minor} OK')"
        try:
            p = self._exec_python("-c", test_script)
            p.wait()
            if p.returncode != 0:
                stderr = p.stderr.read()
                raise RuntimeError(
                    f"INFRASTRUCTURE_ERROR: Python environment check failed. "
                    f"stderr: {stderr}"
                )
            result = p.stdout.read().strip()
            print(f"Environment verified: {result}")
        except Exception as e:
            if "INFRASTRUCTURE_ERROR" in str(e):
                raise
            raise RuntimeError(
                f"INFRASTRUCTURE_ERROR: Failed to verify Python environment: {e}"
            )

        # Verify working directory exists
        p = self.sandbox.exec("bash", "-c", f"test -d {WORKING_DIR} && echo OK || echo MISSING")
        p.wait()
        result = p.stdout.read().strip()
        if result != "OK":
            raise RuntimeError(
                f"INFRASTRUCTURE_ERROR: Working directory {WORKING_DIR} does not exist in sandbox."
            )

    # RUNTIME PACKAGE INSTALLATION (NO IMAGE REBUILD NEEDED)

    def _get_pip_installer(self) -> str:
        if hasattr(self, '_pip_installer'):
            return self._pip_installer

        try:
            p = self.sandbox.exec("bash", "-c", "which uv 2>/dev/null")
            p.wait()
            if p.returncode == 0:
                self._pip_installer = "uv pip install --no-build-isolation --quiet"
                return self._pip_installer
        except:
            pass

        # Fallback to pip (slower but always available)
        self._pip_installer = f"{self.python_cmd} -m pip install --quiet"
        return self._pip_installer

    def _load_runtime_packages(self) -> list:
        try:
            # Reload volume to see packages saved by previous runs
            self.volume.reload()

            result = self._exec_python("-c", f'''
import json, os
if os.path.exists("{RUNTIME_PACKAGES_PATH}"):
    with open("{RUNTIME_PACKAGES_PATH}") as f:
        print(json.dumps(json.load(f).get("packages", [])))
else:
    print("[]")
''')
            result.wait()
            if result.returncode == 0:
                import json
                return json.loads(result.stdout.read().strip())
        except Exception as e:
            print(f"  Warning: Could not load runtime packages: {e}")
        return []

    def _save_runtime_package(self, package: str) -> None:
        save_script = f'''
import json, os
os.makedirs(os.path.dirname("{RUNTIME_PACKAGES_PATH}"), exist_ok=True)
packages = []
if os.path.exists("{RUNTIME_PACKAGES_PATH}"):
    try:
        with open("{RUNTIME_PACKAGES_PATH}") as f:
            packages = json.load(f).get("packages", [])
    except: pass
if "{package}" not in packages:
    packages.append("{package}")
    with open("{RUNTIME_PACKAGES_PATH}", "w") as f:
        json.dump({{"packages": packages}}, f, indent=2)
    print("Persisted {package} to runtime_packages.json")
'''
        p = self._exec_python("-c", save_script)
        p.wait()
        # Note: Volume data is auto-persisted when sandbox terminates.
        # commit() can only be called from inside a Modal function, not from local subprocess.

    def _is_package_installed(self, package: str) -> bool:
        # Strip version specifiers and extras: "biopython==1.0[extra]" -> "biopython"
        pkg_name = package.split("==")[0].split("[")[0].split(">=")[0].split("<=")[0]
        # Use detected Python to ensure we check the same interpreter that runs predictions
        # In micromamba+uv envs, 'python' and 'python3' can be different interpreters!
        python_cmd = getattr(self, 'python_cmd', 'python3')
        p = self.sandbox.exec("bash", "-c", f"{python_cmd} -m pip show {pkg_name} >/dev/null 2>&1 && echo INSTALLED || echo NOT_INSTALLED")
        p.wait()
        return "INSTALLED" in p.stdout.read()

    def _install_runtime_packages(self) -> None:
        runtime_pkgs = self._load_runtime_packages()
        if not runtime_pkgs:
            return

        print(f"Installing {len(runtime_pkgs)} runtime packages (no rebuild)...")

        # Check which packages actually need installation
        to_install = []
        for pkg in runtime_pkgs:
            if not self._is_package_installed(pkg):
                to_install.append(pkg)
            else:
                print(f"  {pkg}: already installed")

        if not to_install:
            print("  All runtime packages already installed")
            return

        # Use detected installer (uv preferred, pip fallback)
        installer_cmd = self._get_pip_installer()
        installer_name = "uv" if "uv" in installer_cmd else "pip"

        try:
            # Use sandbox.exec for shell commands, NOT _exec_python
            pkg_list = " ".join(to_install)
            p = self.sandbox.exec("bash", "-c", f"{installer_cmd} {pkg_list}")
            p.wait()
            if p.returncode == 0:
                print(f"  Installed via {installer_name}: {', '.join(to_install)}")
            else:
                print(f"  Warning: {installer_name} install returned {p.returncode}")
        except Exception as e:
            print(f"  Warning: Failed to install runtime packages: {e}")

    def _runtime_install_package(self, package: str) -> bool:
        pkg_normalized = package.lower().replace("-", "_").split("==")[0].split("[")[0]

        # Check against FOUNDATION packages (CUDA/compilation required)
        if pkg_normalized in FOUNDATION_SET:
            print(f"  {package} is a foundation package - use NEEDS_REBUILD instead")
            return False  # Signal to caller to use NEEDS_REBUILD

        # Check against CONDA_PROTECTED packages (ABI compatibility)
        if CONDA_PROTECTED:
            conda_protected_normalized = {p.lower().replace("-", "_") for p in CONDA_PROTECTED}
            if pkg_normalized in conda_protected_normalized:
                print(f"  {package} is conda-protected - use NEEDS_REBUILD instead")
                return False  # Signal to caller to use NEEDS_REBUILD

        # Skip if already installed
        if self._is_package_installed(package):
            print(f"  {package}: already installed (skipping)")
            return True

        installer_cmd = self._get_pip_installer()
        installer_name = "uv" if "uv" in installer_cmd else "pip"
        print(f"Runtime installing {package} (no rebuild, using {installer_name})...")

        try:
            # Use sandbox.exec for shell commands, NOT _exec_python
            p = self.sandbox.exec("bash", "-c", f"{installer_cmd} {package}")
            p.wait()
            if p.returncode == 0:
                print(f"  Installed {package}")
                # Persist for future runs (includes volume.commit())
                self._save_runtime_package(package)
                return True
            else:
                print(f"  Failed to install {package}: exit code {p.returncode}")
                return False
        except Exception as e:
            print(f"  Failed to install {package}: {e}")
            return False

    def _exec_python(self, *args) -> "modal.sandbox.ContainerProcess":
        if not self.python_cmd:
            raise RuntimeError(
                "INFRASTRUCTURE_ERROR: python_cmd not set. Call _detect_python() first."
            )

        # Prepend cache environment variables to exec calls
        # Modal Sandbox.create() doesn't support 'environment' parameter,
        # so we set env vars inline with each command execution
        env_prefix = " ".join([f"{k}={v}" for k, v in CACHE_ENV_VARS.items()])

        # Properly quote arguments for shell safety (prevents f-string quote conflicts)
        quoted_args = " ".join([shlex.quote(arg) for arg in args])

        # Handle compound commands like "micromamba run -n env python"
        # Always use bash -c with env prefix for consistent env var handling
        full_cmd = f"{env_prefix} {self.python_cmd} {quoted_args}"
        return self.sandbox.exec("bash", "-c", full_cmd)

    def create(self, timeout_minutes: int = None):
        timeout_minutes = timeout_minutes or SANDBOX_TIMEOUT_MINUTES


        print("Creating Modal Sandbox (CPU-only mode)...")


        print("Using from-scratch build with micromamba + uv")


        with modal.enable_output():
            self.sandbox = modal.Sandbox.create(
                image=self.image,

                # Volume mounts for persistent caching (re-enabled Jan 2026 after Modal v1.2.5 fix)
                # - /mnt/data: Per-repo checkpoint storage (survives retries)
                # - /mnt/cache: Shared HuggingFace/torch cache (survives across ALL repos)
                # This prevents re-downloading 4GB+ model weights on every retry!
                volumes={
                    "/mnt/data": self.volume,
                    "/mnt/cache": self.cache_volume,
                },
                # NOTE: Cache env vars are set via env_prefix in _exec_python()
                # Modal Sandbox.create() doesn't support 'environment' parameter
                workdir=WORKING_DIR,
                timeout=timeout_minutes * 60,
                app=self.app,
            )
        print("Sandbox created successfully.")

        # ─── CACHE VOLUME NOTE ───
        # Modal Volumes mounted in Sandboxes are automatically consistent.
        # The volume.reload()/commit() SDK methods can only be called from INSIDE
        # a running Modal function, not from the local debugger subprocess.
        # Files written to /mnt/cache are auto-persisted when the sandbox terminates.
        print("Cache volume mounted at /mnt/cache (HF models may be pre-cached)")

        # ─── PRE-FLIGHT VERIFICATION ───
        # Detect working Python executable and verify environment
        # Raises INFRASTRUCTURE_ERROR if issues found (caught by orchestration3)
        print("Running pre-flight verification...")
        self._detect_python()
        self._verify_environment()
        print("Pre-flight verification passed.")

        # ─── INSTALL RUNTIME PACKAGES (no rebuild needed!) ───
        # Load packages saved by previous debugging sessions from Modal Volume
        self._install_runtime_packages()

        return self.sandbox

    def ensure_checkpoint(self, checkpoint_name: str) -> str:
        # No checkpoint needed for USalign (native C++ binary)
        return ""


    def _upload_file_chunked(self, local_path: Path, remote_path: str, chunk_size: int = 40000) -> None:
        import base64

        file_bytes = local_path.read_bytes()
        total_size = len(file_bytes)

        if total_size == 0:
            # Empty file - just touch it
            p = self.sandbox.exec("bash", "-c", f"touch {remote_path}", timeout=30)
            p.wait()
            return

        file_content = base64.b64encode(file_bytes).decode('ascii')

        # Use echo pipe instead of stdin streaming (Modal stdin is broken)
        # Chunk if needed to stay under ARG_MAX (~128KB on Linux, but Modal may have lower limits)
        max_chunk_encoded = 50000  # Safe limit for base64 encoded data in command args

        if len(file_content) <= max_chunk_encoded:
            # Small file - single command
            p = self.sandbox.exec("bash", "-c", f"echo -n {file_content} | base64 -d > {remote_path}", timeout=120)
            p.wait()
        else:
            # Large file - chunk and append
            chunks = [file_content[i:i + max_chunk_encoded] for i in range(0, len(file_content), max_chunk_encoded)]
            for idx, chunk in enumerate(chunks):
                if idx == 0:
                    # First chunk - overwrite
                    p = self.sandbox.exec("bash", "-c", f"echo -n {chunk} | base64 -d > {remote_path}", timeout=120)
                else:
                    # Subsequent chunks - append
                    p = self.sandbox.exec("bash", "-c", f"echo -n {chunk} | base64 -d >> {remote_path}", timeout=120)
                p.wait()

    def _upload_directory(self, local_dir: Path, remote_dir: str) -> int:
        import base64

        # Create remote directory
        p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_dir}")
        p.wait()

        uploaded_count = 0
        for local_file in local_dir.rglob("*"):
            if local_file.is_file():
                # Preserve relative path structure
                rel_path = local_file.relative_to(local_dir)
                remote_path = f"{remote_dir}/{rel_path}"

                # Ensure parent directory exists
                remote_parent = str(Path(remote_path).parent)
                p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_parent}")
                p.wait()

                # Upload file
                self._upload_file_chunked(local_file, remote_path)
                uploaded_count += 1

        return uploaded_count

    def upload_inputs(self, **input_files) -> Dict[str, str]:
        remote_paths = {}


        if "structure1" in input_files:
            input_value = input_files["structure1"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["structure1"] = input_value
                print(f"  Using cached: structure1 = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "file"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["structure1"]
                    if value is not None:
                        remote_paths["structure1"] = str(value)
                        print(f"  Value: structure1 = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/structure1.pdb".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["structure1"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["structure1"])
                    remote_path = "/root/structure1.pdb".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["structure1"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: structure1 expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["structure1"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["structure1"])
                    remote_path = "/root/structure1.pdb".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["structure1"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "structure2" in input_files:
            input_value = input_files["structure2"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["structure2"] = input_value
                print(f"  Using cached: structure2 = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "file"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["structure2"]
                    if value is not None:
                        remote_paths["structure2"] = str(value)
                        print(f"  Value: structure2 = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/structure2.pdb".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["structure2"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["structure2"])
                    remote_path = "/root/structure2.pdb".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["structure2"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: structure2 expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["structure2"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["structure2"])
                    remote_path = "/root/structure2.pdb".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["structure2"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "mol" in input_files:
            input_value = input_files["mol"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["mol"] = input_value
                print(f"  Using cached: mol = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["mol"]
                    if value is not None:
                        remote_paths["mol"] = str(value)
                        print(f"  Value: mol = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["mol"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["mol"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["mol"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: mol expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["mol"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["mol"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["mol"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "mm" in input_files:
            input_value = input_files["mm"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["mm"] = input_value
                print(f"  Using cached: mm = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["mm"]
                    if value is not None:
                        remote_paths["mm"] = str(value)
                        print(f"  Value: mm = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["mm"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["mm"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["mm"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: mm expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["mm"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["mm"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["mm"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "ter" in input_files:
            input_value = input_files["ter"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["ter"] = input_value
                print(f"  Using cached: ter = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["ter"]
                    if value is not None:
                        remote_paths["ter"] = str(value)
                        print(f"  Value: ter = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["ter"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["ter"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["ter"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: ter expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["ter"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["ter"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["ter"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "TMscore" in input_files:
            input_value = input_files["TMscore"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["TMscore"] = input_value
                print(f"  Using cached: TMscore = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["TMscore"]
                    if value is not None:
                        remote_paths["TMscore"] = str(value)
                        print(f"  Value: TMscore = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["TMscore"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["TMscore"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["TMscore"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: TMscore expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["TMscore"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["TMscore"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["TMscore"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "byresi" in input_files:
            input_value = input_files["byresi"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["byresi"] = input_value
                print(f"  Using cached: byresi = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["byresi"]
                    if value is not None:
                        remote_paths["byresi"] = str(value)
                        print(f"  Value: byresi = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["byresi"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["byresi"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["byresi"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: byresi expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["byresi"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["byresi"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["byresi"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "I" in input_files:
            input_value = input_files["I"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["I"] = input_value
                print(f"  Using cached: I = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "file"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["I"]
                    if value is not None:
                        remote_paths["I"] = str(value)
                        print(f"  Value: I = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/align.txt".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["I"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["I"])
                    remote_path = "/root/align.txt".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["I"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: I expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["I"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["I"])
                    remote_path = "/root/align.txt".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["I"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "i" in input_files:
            input_value = input_files["i"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["i"] = input_value
                print(f"  Using cached: i = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "file"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["i"]
                    if value is not None:
                        remote_paths["i"] = str(value)
                        print(f"  Value: i = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/align.txt".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["i"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["i"])
                    remote_path = "/root/align.txt".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["i"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: i expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["i"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["i"])
                    remote_path = "/root/align.txt".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["i"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "m" in input_files:
            input_value = input_files["m"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["m"] = input_value
                print(f"  Using cached: m = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "file"
                is_output = True

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["m"]
                    if value is not None:
                        remote_paths["m"] = str(value)
                        print(f"  Value: m = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/matrix.txt".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["m"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["m"])
                    remote_path = "/root/matrix.txt".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["m"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: m expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["m"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["m"])
                    remote_path = "/root/matrix.txt".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["m"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "d" in input_files:
            input_value = input_files["d"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["d"] = input_value
                print(f"  Using cached: d = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["d"]
                    if value is not None:
                        remote_paths["d"] = str(value)
                        print(f"  Value: d = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["d"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["d"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["d"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: d expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["d"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["d"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["d"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "u" in input_files:
            input_value = input_files["u"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["u"] = input_value
                print(f"  Using cached: u = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["u"]
                    if value is not None:
                        remote_paths["u"] = str(value)
                        print(f"  Value: u = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["u"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["u"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["u"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: u expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["u"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["u"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["u"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "L" in input_files:
            input_value = input_files["L"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["L"] = input_value
                print(f"  Using cached: L = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["L"]
                    if value is not None:
                        remote_paths["L"] = str(value)
                        print(f"  Value: L = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["L"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["L"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["L"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: L expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["L"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["L"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["L"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "o" in input_files:
            input_value = input_files["o"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["o"] = input_value
                print(f"  Using cached: o = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = True

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["o"]
                    if value is not None:
                        remote_paths["o"] = str(value)
                        print(f"  Value: o = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/sup".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["o"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["o"])
                    remote_path = "/root/sup".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["o"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: o expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["o"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["o"])
                    remote_path = "/root/sup".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["o"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "rasmol" in input_files:
            input_value = input_files["rasmol"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["rasmol"] = input_value
                print(f"  Using cached: rasmol = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = True

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["rasmol"]
                    if value is not None:
                        remote_paths["rasmol"] = str(value)
                        print(f"  Value: rasmol = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/sup".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["rasmol"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["rasmol"])
                    remote_path = "/root/sup".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["rasmol"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: rasmol expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["rasmol"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["rasmol"])
                    remote_path = "/root/sup".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["rasmol"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "chimerax" in input_files:
            input_value = input_files["chimerax"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["chimerax"] = input_value
                print(f"  Using cached: chimerax = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = True

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["chimerax"]
                    if value is not None:
                        remote_paths["chimerax"] = str(value)
                        print(f"  Value: chimerax = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/sup".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["chimerax"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["chimerax"])
                    remote_path = "/root/sup".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["chimerax"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: chimerax expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["chimerax"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["chimerax"])
                    remote_path = "/root/sup".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["chimerax"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "do" in input_files:
            input_value = input_files["do"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["do"] = input_value
                print(f"  Using cached: do = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "bool"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["do"]
                    if value is not None:
                        remote_paths["do"] = str(value)
                        print(f"  Value: do = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["do"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["do"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["do"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: do expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["do"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["do"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["do"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "a" in input_files:
            input_value = input_files["a"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["a"] = input_value
                print(f"  Using cached: a = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["a"]
                    if value is not None:
                        remote_paths["a"] = str(value)
                        print(f"  Value: a = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["a"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["a"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["a"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: a expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["a"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["a"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["a"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "fast" in input_files:
            input_value = input_files["fast"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["fast"] = input_value
                print(f"  Using cached: fast = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "bool"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["fast"]
                    if value is not None:
                        remote_paths["fast"] = str(value)
                        print(f"  Value: fast = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["fast"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["fast"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["fast"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: fast expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["fast"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["fast"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["fast"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "se" in input_files:
            input_value = input_files["se"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["se"] = input_value
                print(f"  Using cached: se = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "bool"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["se"]
                    if value is not None:
                        remote_paths["se"] = str(value)
                        print(f"  Value: se = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["se"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["se"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["se"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: se expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["se"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["se"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["se"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "v" in input_files:
            input_value = input_files["v"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["v"] = input_value
                print(f"  Using cached: v = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "bool"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["v"]
                    if value is not None:
                        remote_paths["v"] = str(value)
                        print(f"  Value: v = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["v"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["v"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["v"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: v expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["v"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["v"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["v"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "seq" in input_files:
            input_value = input_files["seq"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["seq"] = input_value
                print(f"  Using cached: seq = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "bool"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["seq"]
                    if value is not None:
                        remote_paths["seq"] = str(value)
                        print(f"  Value: seq = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["seq"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["seq"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["seq"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: seq expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["seq"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["seq"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["seq"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "cp" in input_files:
            input_value = input_files["cp"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["cp"] = input_value
                print(f"  Using cached: cp = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "bool"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["cp"]
                    if value is not None:
                        remote_paths["cp"] = str(value)
                        print(f"  Value: cp = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["cp"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["cp"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["cp"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: cp expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["cp"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["cp"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["cp"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "dir" in input_files:
            input_value = input_files["dir"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["dir"] = input_value
                print(f"  Using cached: dir = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "directory"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["dir"]
                    if value is not None:
                        remote_paths["dir"] = str(value)
                        print(f"  Value: dir = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/chains/".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["dir"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["dir"])
                    remote_path = "/root/chains/".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["dir"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: dir expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["dir"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["dir"])
                    remote_path = "/root/chains/".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["dir"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "dir1" in input_files:
            input_value = input_files["dir1"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["dir1"] = input_value
                print(f"  Using cached: dir1 = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "directory"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["dir1"]
                    if value is not None:
                        remote_paths["dir1"] = str(value)
                        print(f"  Value: dir1 = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/chains1/".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["dir1"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["dir1"])
                    remote_path = "/root/chains1/".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["dir1"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: dir1 expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["dir1"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["dir1"])
                    remote_path = "/root/chains1/".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["dir1"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "dir2" in input_files:
            input_value = input_files["dir2"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["dir2"] = input_value
                print(f"  Using cached: dir2 = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "directory"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["dir2"]
                    if value is not None:
                        remote_paths["dir2"] = str(value)
                        print(f"  Value: dir2 = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/chains2/".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["dir2"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["dir2"])
                    remote_path = "/root/chains2/".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["dir2"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: dir2 expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["dir2"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["dir2"])
                    remote_path = "/root/chains2/".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["dir2"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "suffix" in input_files:
            input_value = input_files["suffix"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["suffix"] = input_value
                print(f"  Using cached: suffix = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["suffix"]
                    if value is not None:
                        remote_paths["suffix"] = str(value)
                        print(f"  Value: suffix = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["suffix"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["suffix"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["suffix"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: suffix expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["suffix"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["suffix"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["suffix"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "atom" in input_files:
            input_value = input_files["atom"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["atom"] = input_value
                print(f"  Using cached: atom = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["atom"]
                    if value is not None:
                        remote_paths["atom"] = str(value)
                        print(f"  Value: atom = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["atom"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["atom"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["atom"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: atom expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["atom"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["atom"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["atom"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "split" in input_files:
            input_value = input_files["split"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["split"] = input_value
                print(f"  Using cached: split = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["split"]
                    if value is not None:
                        remote_paths["split"] = str(value)
                        print(f"  Value: split = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["split"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["split"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["split"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: split expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["split"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["split"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["split"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "outfmt" in input_files:
            input_value = input_files["outfmt"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["outfmt"] = input_value
                print(f"  Using cached: outfmt = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["outfmt"]
                    if value is not None:
                        remote_paths["outfmt"] = str(value)
                        print(f"  Value: outfmt = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["outfmt"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["outfmt"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["outfmt"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: outfmt expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["outfmt"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["outfmt"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["outfmt"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "TMcut" in input_files:
            input_value = input_files["TMcut"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["TMcut"] = input_value
                print(f"  Using cached: TMcut = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["TMcut"]
                    if value is not None:
                        remote_paths["TMcut"] = str(value)
                        print(f"  Value: TMcut = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["TMcut"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["TMcut"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["TMcut"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: TMcut expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["TMcut"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["TMcut"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["TMcut"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "mirror" in input_files:
            input_value = input_files["mirror"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["mirror"] = input_value
                print(f"  Using cached: mirror = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["mirror"]
                    if value is not None:
                        remote_paths["mirror"] = str(value)
                        print(f"  Value: mirror = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["mirror"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["mirror"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["mirror"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: mirror expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["mirror"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["mirror"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["mirror"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "het" in input_files:
            input_value = input_files["het"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["het"] = input_value
                print(f"  Using cached: het = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["het"]
                    if value is not None:
                        remote_paths["het"] = str(value)
                        print(f"  Value: het = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["het"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["het"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["het"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: het expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["het"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["het"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["het"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "full" in input_files:
            input_value = input_files["full"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["full"] = input_value
                print(f"  Using cached: full = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["full"]
                    if value is not None:
                        remote_paths["full"] = str(value)
                        print(f"  Value: full = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["full"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["full"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["full"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: full expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["full"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["full"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["full"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "infmt1" in input_files:
            input_value = input_files["infmt1"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["infmt1"] = input_value
                print(f"  Using cached: infmt1 = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["infmt1"]
                    if value is not None:
                        remote_paths["infmt1"] = str(value)
                        print(f"  Value: infmt1 = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["infmt1"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["infmt1"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["infmt1"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: infmt1 expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["infmt1"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["infmt1"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["infmt1"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "infmt2" in input_files:
            input_value = input_files["infmt2"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["infmt2"] = input_value
                print(f"  Using cached: infmt2 = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["infmt2"]
                    if value is not None:
                        remote_paths["infmt2"] = str(value)
                        print(f"  Value: infmt2 = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["infmt2"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["infmt2"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["infmt2"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: infmt2 expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["infmt2"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["infmt2"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["infmt2"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "chainmap" in input_files:
            input_value = input_files["chainmap"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["chainmap"] = input_value
                print(f"  Using cached: chainmap = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "file"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["chainmap"]
                    if value is not None:
                        remote_paths["chainmap"] = str(value)
                        print(f"  Value: chainmap = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "/root/chainmap.txt".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["chainmap"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["chainmap"])
                    remote_path = "/root/chainmap.txt".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["chainmap"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: chainmap expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["chainmap"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["chainmap"])
                    remote_path = "/root/chainmap.txt".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["chainmap"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "chain1" in input_files:
            input_value = input_files["chain1"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["chain1"] = input_value
                print(f"  Using cached: chain1 = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["chain1"]
                    if value is not None:
                        remote_paths["chain1"] = str(value)
                        print(f"  Value: chain1 = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["chain1"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["chain1"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["chain1"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: chain1 expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["chain1"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["chain1"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["chain1"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "chain2" in input_files:
            input_value = input_files["chain2"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["chain2"] = input_value
                print(f"  Using cached: chain2 = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["chain2"]
                    if value is not None:
                        remote_paths["chain2"] = str(value)
                        print(f"  Value: chain2 = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["chain2"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["chain2"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["chain2"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: chain2 expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["chain2"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["chain2"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["chain2"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "model1" in input_files:
            input_value = input_files["model1"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["model1"] = input_value
                print(f"  Using cached: model1 = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["model1"]
                    if value is not None:
                        remote_paths["model1"] = str(value)
                        print(f"  Value: model1 = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["model1"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["model1"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["model1"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: model1 expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["model1"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["model1"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["model1"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")

        if "model2" in input_files:
            input_value = input_files["model2"]

            # Check if this is already a remote path (e.g., from ensure_checkpoint())
            # Remote paths on Modal sandbox start with /mnt/data/ (checkpoint cache)
            if isinstance(input_value, str) and input_value.startswith("/mnt/data/"):
                # Already a remote path - use directly without uploading
                remote_paths["model2"] = input_value
                print(f"  Using cached: model2 = {Path(input_value).name}")
            elif input_value is not None:
                # Normal upload logic for local files
                input_type = "value"
                is_output = False

                if input_type in ("value", "bool"):
                    # VALUE/BOOL INPUT: Pass through directly (no file upload needed)
                    # Used for CLI args like --num_designs 10, --debug, --verbose, etc.
                    value = input_files["model2"]
                    if value is not None:
                        remote_paths["model2"] = str(value)
                        print(f"  Value: model2 = {value}")
                elif is_output:
                    # OUTPUT DIRECTORY: Just create it remotely, don't upload
                    # This is where the tool will write its outputs
                    remote_path = "".format(**input_files)
                    p = self.sandbox.exec("bash", "-c", f"mkdir -p {remote_path}", timeout=30)
                    p.wait()
                    remote_paths["model2"] = remote_path
                    print(f"  Created output directory: {remote_path}")
                elif input_type == "directory":
                    # DIRECTORY INPUT: Upload entire directory recursively (source="local")
                    local_path = Path(input_files["model2"])
                    remote_path = "".format(**input_files)
                    if local_path.is_dir():
                        file_count = self._upload_directory(local_path, remote_path)
                        remote_paths["model2"] = remote_path
                        print(f"  Uploaded directory: {local_path.name}/ ({file_count} files) → {remote_path}")
                    else:
                        print(f"  Warning: model2 expected directory but got file: {local_path}")
                        # Fallback: treat as single file
                        self._upload_file_chunked(local_path, remote_path)
                        remote_paths["model2"] = remote_path
                else:
                    # FILE INPUT: Upload single file
                    local_path = Path(input_files["model2"])
                    remote_path = "".format(**input_files)
                    self._upload_file_chunked(local_path, remote_path)
                    remote_paths["model2"] = remote_path
                    print(f"  Uploaded: {local_path.name} → {remote_path}")


        return remote_paths

    def _build_command(
        self,
        remote_paths: Dict[str, str],
        checkpoint_path: str,
        output_name: str,
        **extra_args
    ) -> str:
        """
        Build prediction command with type-aware argument handling.

        This replaces PREDICTION_CMD.format() with programmatic command construction
        that correctly handles boolean flags (store_true) vs regular arguments.

        Boolean flags (input_type == "bool"):
          - Include flag ONLY (no value) if the input is truthy
          - Example: --no_final_step_noise (flag only, no value)

        Regular args (file, directory, value):
          - Include flag + value
          - Example: --input /path/to/file.pdb

        Args:
            remote_paths: Dict mapping input names to their values/paths
            checkpoint_path: Path to checkpoint file
            output_name: Output filename

        Returns:
            Complete command string ready for execution
        """
        import shlex
        from pathlib import Path

        # Start with base command
        cmd_parts = shlex.split(PREDICTION_CMD_BASE)

        # Track checkpoint name for repos that expect just the stem
        checkpoint_name = Path(checkpoint_path).stem if checkpoint_path else ""

        # Process each input from INPUTS list
        for inp in INPUTS:
            name = inp.get("name", "")
            flag = inp.get("flag", "")
            input_type = inp.get("input_type", "file")
            is_output = inp.get("is_output", False)
            inp_remote_path = inp.get("remote_path", "")

            if is_output:
                # OUTPUT ARG: Always use fixed OUTPUT_DIR (simple, predictable)
                if flag:
                    ext = inp.get("extension", "")
                    output_path = f"{OUTPUT_DIR}/{name}{ext}" if ext else OUTPUT_DIR
                    cmd_parts.extend([flag, output_path])
                continue

            if input_type == "bool":
                # BOOLEAN FLAG: include flag only (no value) if truthy
                # Get value from remote_paths if provided, otherwise use default
                value = remote_paths.get(name, inp.get("default", False))

                # Convert string representations to bool
                if isinstance(value, str):
                    value = value.lower() not in ("false", "0", "no", "", "none")

                if value and flag:
                    cmd_parts.append(flag)
                    print(f"  Bool flag: {flag} (enabled)")

            elif input_type in ("file", "directory", "value"):
                # REGULAR ARG: include flag + value if value exists
                if name in remote_paths and remote_paths[name]:
                    value = str(remote_paths[name])
                    if flag:
                        cmd_parts.extend([flag, value])
                    else:
                        # Positional argument
                        cmd_parts.append(value)

        # Add checkpoint (handle both full path and name-only formats)
        # Check PREDICTION_CMD to see which format is expected
        if "{checkpoint}" in PREDICTION_CMD or "--checkpoint" in PREDICTION_CMD:
            if checkpoint_path:
                cmd_parts.extend(["--checkpoint", checkpoint_path])
        if "{checkpoint_name}" in PREDICTION_CMD:
            if checkpoint_name:
                cmd_parts.extend(["--checkpoint_name", checkpoint_name])

        # NOTE: Outputs are handled in the INPUTS loop above (is_output=True entries)
        # Only add output flags if defined in INPUTS with is_output=True and a flag
        # Do NOT unconditionally add --output - many tools don't support it

        # Add any extra args
        for key, value in extra_args.items():
            if value is not None:
                cmd_parts.extend([f"--{key}", str(value)])

        # Build final command with proper quoting
        return " ".join(shlex.quote(p) for p in cmd_parts)

    def run_prediction(
        self,
        remote_inputs: Dict[str, str],
        checkpoint_path: str,
        output_name: str,
        **extra_args
    ) -> PredictionResult:
        """
        Run prediction command and capture result.

        Args:
            remote_inputs: Dict mapping input names to remote paths
            checkpoint_path: Path to checkpoint file in sandbox
            output_name: Name for output file
            **extra_args: Additional arguments to pass to prediction command

        Returns:
            PredictionResult with success status and captured output
        """
        # ─── STORE FOR DOWNLOAD DISCOVERY ───
        # Save remote_inputs so download_outputs() can find the output directory
        self._last_remote_inputs = remote_inputs
        self._last_output_name = output_name

        # Build command with type-aware handling (bool flags get no values)
        cmd = self._build_command(remote_inputs, checkpoint_path, output_name, **extra_args)

        # Substitute hardcoded 'python' with detected python_cmd
        # This handles cases where the Docker image uses conda/micromamba environments
        import re
        if re.match(r'^python3?\s', cmd):
            # Replace 'python' or 'python3' at start with detected python command
            cmd = re.sub(r'^python3?\s', f'{self.python_cmd} ', cmd)
        elif ' python ' in cmd or ' python3 ' in cmd:
            # Handle 'python -m module' style commands embedded in other commands
            cmd = cmd.replace(' python ', f' {self.python_cmd} ')
            cmd = cmd.replace(' python3 ', f' {self.python_cmd} ')

        # Ensure output directory exists
        self.sandbox.exec("bash", "-c", f"mkdir -p {OUTPUT_DIR}", timeout=30)

        # Set cache env vars so HuggingFace/torch models go to mounted volume
        env_prefix = " ".join([f"{k}={v}" for k, v in CACHE_ENV_VARS.items()])
        full_cmd = f"{env_prefix} {cmd}"

        print(f"\n{'═'*70}")
        print(f"Running prediction...")
        print(f"Command: {cmd}")
        print(f"{'═'*70}\n")

        p = self.sandbox.exec("bash", "-c", full_cmd, timeout=PREDICTION_TIMEOUT_SECONDS)

        # Stream stdout in real-time
        stdout_lines = []
        for line in p.stdout:
            print(line, end="")
            stdout_lines.append(line)

        # Capture stderr
        stderr = p.stderr.read()
        if stderr:
            print(f"\nSTDERR:\n{stderr}")

        p.wait()

        return PredictionResult(
            success=(p.returncode == 0),
            stdout="".join(stdout_lines),
            stderr=stderr,
            returncode=p.returncode,
        )

    def download_outputs(self, output_name: str, local_dir: Optional[Path] = None) -> List[Path]:
        local_dir = local_dir or Path.cwd()
        downloaded = []
        import base64

        # ─── USE FIXED OUTPUT DIRECTORY ───
        # All outputs go to OUTPUT_DIR (created in run_prediction)
        output_dir = OUTPUT_DIR

        print(f"\n{'─'*50}")
        print(f"Collecting outputs from: {output_dir}")
        print(f"{'─'*50}")

        # ─── PRIMARY: DISCOVER ALL FILES IN OUTPUT DIRECTORY ───
        find_cmd = f"find {output_dir} -type f 2>/dev/null | head -500"
        p = self.sandbox.exec("bash", "-c", find_cmd, timeout=60)
        p.wait()
        files = [f.strip() for f in p.stdout.read().split('\n') if f.strip()]

        # ─── FALLBACK: SEARCH FOR COMMON OUTPUT EXTENSIONS ───
        if not files:
            print(f"  No files in {output_dir}, searching {WORKING_DIR} for outputs...")

            # Common bioinformatics/ML output extensions
            extensions = ["fa", "fasta", "pdb", "sdf", "mol2", "json", "csv", "tsv", "npy", "pt", "pkl"]
            ext_pattern = " -o ".join([f'-name "*.{ext}"' for ext in extensions])
            fallback_cmd = f"find {WORKING_DIR} -type f \\( {ext_pattern} \\) 2>/dev/null | head -200"

            p = self.sandbox.exec("bash", "-c", fallback_cmd, timeout=60)
            p.wait()
            files = [f.strip() for f in p.stdout.read().split('\n') if f.strip()]

            # Filter out input files and checkpoints (heuristic)
            files = [f for f in files if not any(x in f.lower() for x in ['input', 'checkpoint', 'weight', 'model_param'])]

        if not files:
            print("  ⚠ Warning: No output files found")
            return downloaded

        print(f"  Found {len(files)} output file(s)")

        # ─── DOWNLOAD ALL DISCOVERED FILES ───
        for remote_file in files:
            try:
                # Compute relative path for local storage (preserve directory structure)
                try:
                    rel_path = Path(remote_file).relative_to(output_dir)
                except ValueError:
                    try:
                        rel_path = Path(remote_file).relative_to(WORKING_DIR)
                    except ValueError:
                        rel_path = Path(remote_file).name

                local_path = local_dir / rel_path
                local_path.parent.mkdir(parents=True, exist_ok=True)

                # Download via base64 encoding
                p = self.sandbox.exec("bash", "-c", f"base64 '{remote_file}'", timeout=120)
                encoded_data = p.stdout.read().strip()
                p.wait()

                if encoded_data and p.returncode == 0:
                    try:
                        data = base64.b64decode(encoded_data)
                        local_path.write_bytes(data)
                        downloaded.append(local_path)
                        # Show relative path for cleaner output
                        print(f"  ✓ {rel_path}")
                    except Exception as decode_err:
                        print(f"  ✗ Failed to decode {rel_path}: {decode_err}")
                else:
                    print(f"  ✗ Failed to read {remote_file}")

            except Exception as e:
                print(f"  ✗ Error downloading {remote_file}: {e}")

        # ─── ADVISORY VALIDATION ───
        # Check if we got expected file types (warn but don't fail)
        expected_extensions = set()

        expected_extensions.add("")

        expected_extensions.add(".txt")

        expected_extensions.add("")


        if expected_extensions and downloaded:
            found_extensions = {p.suffix.lower() for p in downloaded}
            missing = expected_extensions - found_extensions - {''}  # Remove empty string
            if missing:
                print(f"\n  ⚠ Advisory: Expected {missing} files but found {found_extensions}")
                print(f"    (This may be normal - tool output format may differ from config)")

        print(f"{'─'*50}")
        print(f"Downloaded {len(downloaded)} file(s) to {local_dir}")

        return downloaded

    def sync_local_changes(self):
        import hashlib

        print("Syncing local changes to sandbox...")
        synced_count = 0
        skipped_count = 0

        # Exclude fixmyrepo/ - debugger runs locally, not in sandbox (no need to sync)
        SYNC_EXCLUDE_DIRS = {'.venv', 'venv', '.git', '__pycache__', '.pytest_cache',
                            'node_modules', '.mypy_cache', '.tox', 'dist', 'build',
                            '.eggs', 'site-packages', 'fixmyrepo'}

        for pattern in SYNC_PATTERNS:
            for local_path in self.local_dir.glob(pattern):
                if local_path.is_file():
                    rel_path = local_path.relative_to(self.local_dir)
                    if any(ex in rel_path.parts for ex in SYNC_EXCLUDE_DIRS):
                        continue

                    rel_path_str = str(rel_path)
                    try:
                        file_bytes = local_path.read_bytes()
                        file_hash = hashlib.md5(file_bytes).hexdigest()

                        if self._synced_hashes.get(rel_path_str) == file_hash:
                            skipped_count += 1
                            continue

                        remote_path = f"{WORKING_DIR}/{rel_path}"
                        parent = str(Path(remote_path).parent)
                        self.sandbox.exec("bash", "-c", f"mkdir -p {parent}").wait()

                        # Use _upload_file_chunked which uses echo pipe (Modal stdin is broken)
                        self._upload_file_chunked(local_path, remote_path)

                        self._synced_hashes[rel_path_str] = file_hash
                        print(f"  Synced: {rel_path}")
                        synced_count += 1
                    except Exception as e:
                        print(f"  Failed to sync {rel_path}: {e}")

        if synced_count > 0:
            print(f"Synced {synced_count} changed file(s), skipped {skipped_count} unchanged.")

    def terminate(self):
        if self.sandbox:
            print("Terminating sandbox...")
            self.sandbox.terminate()
            self.sandbox = None

# CLAUDE AGENT INTEGRATION - THE CORE DEBUGGING LOGIC

async def fix_error_with_claude(
    client: ClaudeSDKClient,
    error_stdout: str,
    error_stderr: str,
    attempt: int,
    manager: "ModalSandboxManager",  # Required for runtime package installation
):
    """
    Send error to Claude Agent and let it fix the code.

    This is the CORE of the autonomous debugging loop:
    1. Claude analyzes the error output
    2. Claude edits local files to fix the issue
    3. Changes are synced to sandbox (handled by caller)
    4. Returns status indicating what to do next

    IMPORTANT: Uses ClaudeSDKClient for session continuity - Claude remembers
    previous fix attempts and won't repeat failed fixes.

    Args:
        client: ClaudeSDKClient instance (maintains conversation history)
        error_stdout: Captured stdout from failed prediction
        error_stderr: Captured stderr from failed prediction
        attempt: Current attempt number
        manager: ModalSandboxManager instance for runtime package installation

    Returns:
        True - Claude made fixes, should retry in same sandbox
        False - Claude cannot fix (CANNOT_FIX), stop trying
        "NEEDS_REBUILD" - Claude added FOUNDATION packages, needs image rebuild
        "RUNTIME_INSTALLED" - Claude added runtime package, retry immediately
    """

    # ─── CLAUDE FIXING PROMPT ───
    # For first attempt, provide full context. For follow-ups, Claude remembers.
    if attempt == 1:
        prompt = f"""Debugging {REPO_NAME}. Prediction failed.

## ERROR
```
{error_stdout[-3000:]}

{error_stderr[-2000:] if error_stderr else ""}
```

## CONTEXT
Repository: {REPO_NAME}
Sandbox working directory: {WORKING_DIR}
{REPO_NOTES}
{("## EXECUTION STRATEGY (from README)\n" + EXECUTION_STRATEGY[:2000] + "\n") if EXECUTION_STRATEGY else ""}
## PHASE 1: ANALYZE
Identify the error type:
1. **Import/Module error** → missing package or wrong import path
2. **File/Path error** → missing file, wrong path, permission issue
3. **Runtime error** → logic bug, type mismatch, assertion failure
4. **Data error** → input format issue, missing data, schema mismatch

## PHASE 2: CLASSIFY (for package errors only)
For ModuleNotFoundError/ImportError, determine package category:
- **FOUNDATION**: Requires CUDA/compilation at build time (torch, jax, tensorflow, flash-attn, apex, deepspeed, triton, xformers, rdkit, openmm)
- **RUNTIME**: Pure Python or binary wheels that install quickly (everything else)

## PHASE 3: FIX
Apply the appropriate fix based on error type:
- **Code bug** → Edit the source file to fix the issue
- **Missing RUNTIME package** → Signal: `RUNTIME_INSTALL: package_name`
- **Missing FOUNDATION package** → Signal: `NEEDS_REBUILD: package requires compilation`
- **Unfixable environment issue** → Signal: `CANNOT_FIX: reason`

## CONSTRAINTS
- Your file edits sync automatically to the remote sandbox
- Do NOT run shell commands (pip install, python, uv) - they won't work
- Do NOT guess - investigate the actual error traceback
- Do NOT repeat a fix that already failed - try a different approach
- Signal immediately after applying fix (don't continue exploring)

## SIGNALS (respond with ONE)
- `FIXED` - code changes made that address the error
- `RUNTIME_INSTALL: package` - lightweight package, installs in seconds
- `NEEDS_REBUILD: reason` - foundation package, requires image rebuild
- `CANNOT_FIX: reason` - impossible to fix from this context"""
    else:
        # Follow-up prompt - Claude remembers previous context
        prompt = f"""Previous fix failed. New error (attempt {attempt}/{MAX_RETRIES}):

## ERROR
```
{error_stdout[-3000:]}

{error_stderr[-2000:] if error_stderr else ""}
```

## REFLECTION
- Same error → your fix didn't address root cause, try different approach
- New error → progress, but something else broke

## CONSTRAINTS
- You have context from previous attempts - do NOT repeat failed fixes
- Investigate WHY the previous fix didn't work
- Signal immediately after fix

## SIGNALS
- `FIXED` - code changes made
- `RUNTIME_INSTALL: package` - lightweight package
- `NEEDS_REBUILD: reason` - foundation/CUDA package
- `CANNOT_FIX: reason` - truly unfixable"""

    print(f"\n{'═'*70}")
    print(f"Claude is analyzing error (attempt {attempt}/{MAX_RETRIES})...")
    print(f"{'═'*70}\n")

    fixed = False
    gave_up = False
    needs_rebuild = False
    runtime_install_pkg = None

    # Use client.query() for session continuity
    await client.query(prompt)

    async for message in client.receive_response():
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    text = block.text
                    print(text)

                    # Check for RUNTIME_INSTALL first (preferred - no rebuild!)
                    if "RUNTIME_INSTALL:" in text.upper():
                        import re
                        match = re.search(r"RUNTIME_INSTALL:\s*(\S+)", text, re.IGNORECASE)
                        if match:
                            # Strip markdown formatting characters (**, *, `, etc.)
                            runtime_install_pkg = match.group(1).strip().strip('*`_')

                    if "FIXED" in text.upper():
                        fixed = True
                    if "CANNOT_FIX" in text.upper() or "GIVE UP" in text.upper():
                        gave_up = True
                    if "NEEDS_REBUILD" in text.upper():
                        needs_rebuild = True
                        # Print signal for orchestration3 to detect
                        print(f"\nNEEDS_REBUILD: {text}")

        if isinstance(message, ResultMessage):
            if message.is_error:
                print(f"Claude encountered an error: {message.result}")
                gave_up = True

    # ─── HANDLE RUNTIME_INSTALL (highest priority - fastest path) ───
    if runtime_install_pkg:
        pkg_normalized = runtime_install_pkg.lower().replace("-", "_").split("==")[0]

        # Check if it's actually a foundation package
        if pkg_normalized in FOUNDATION_SET:
            print(f"  Note: {runtime_install_pkg} is a foundation package, using NEEDS_REBUILD instead")
            return "NEEDS_REBUILD"

        # Install at runtime using manager (passed as parameter)
        success = manager._runtime_install_package(runtime_install_pkg)
        if success:
            return "RUNTIME_INSTALLED"
        else:
            # Runtime install failed - fall back to image rebuild
            # (package may not exist, network error, or requires compilation)
            print(f"  Runtime install failed for {runtime_install_pkg} - triggering rebuild")
            return "NEEDS_REBUILD"

    # NEEDS_REBUILD means exit immediately so orchestration3 can rebuild
    if needs_rebuild:
        return "NEEDS_REBUILD"  # Special signal for main loop

    if gave_up:
        return False  # Cannot fix

    return True  # Should retry

async def fix_fixmyrepo_debugger_itself(
    error_stdout: str,
    error_stderr: str,
    cwd: str
) -> bool:
    """
    Meta-fix: When CANNOT_FIX occurs, try to fix THIS debugger file.

    This handles environment/image issues by modifying:
    - CONDA_PACKAGES / PIP_PACKAGES lists
    - DOCKER_IMAGE version
    - PATH / environment variables
    - Image build commands

    After fixing, the script will be re-run from scratch to rebuild.

    Uses ClaudeSDKClient for a dedicated meta-fix session.

    Args:
        error_stdout: Captured stdout from failed run
        error_stderr: Captured stderr from failed run
        cwd: Working directory for file operations

    Returns:
        True if Claude fixed this file (should rebuild)
        False if impossible to fix
    """


    image_context = """Image type: Built FROM SCRATCH with micromamba + uv
Editable: CONDA_PACKAGES, PIP_PACKAGES, CONDA_CHANNELS, env vars, run_commands"""


    prompt = f"""Modal sandbox environment failed. Runtime fix not possible.

## ERROR
```
{error_stdout[-4000:]}

{error_stderr[-2000:] if error_stderr else ""}
```

## TARGET
File: `fixmyrepo_debugger.py` (current directory)
{image_context}

## PHASE 1: DIAGNOSE
Identify the failure point:
1. **WHAT failed** — exact command, script, or package
2. **WHERE in build chain** — apt_install, pip_install, conda_install, run_commands
3. **WHY it failed** — missing dependency, version conflict, compilation error, path issue

## PHASE 2: LOCATE
Find the relevant code section in the debugger:
- **Package lists**: `CONDA_PACKAGES`, `PIP_PACKAGES` constants
- **Image definition**: `ModalSandboxManager._build_image()` method
- **Environment**: `.env()` calls for PATH, LD_LIBRARY_PATH, CUDA_HOME
- **Build commands**: `.run_commands()` for setup scripts

## PHASE 3: FIX
Apply a targeted fix:
- **Missing package** → add to appropriate package list
- **Version conflict** → pin or remove conflicting package
- **Build-time CUDA error** → remove package that requires nvcc at build time
- **Path issue** → fix PATH or MAMBA_ROOT_PREFIX in .env()
- **Library mismatch** → add libstdcxx-ng or fix LD_LIBRARY_PATH

## CONSTRAINTS
- Edit ONLY `fixmyrepo_debugger.py` — no other files
- CUDA SDK unavailable at build time — packages requiring nvcc must be removed
- Removing optional packages is valid — check if functionality is core or auxiliary
- Do NOT guess — read the error traceback carefully
- Modal uses /bin/sh — avoid bash-only syntax in run_commands

## SIGNALS
- `FIXED_DEBUGGER` — changes made that address the build failure
- `IMPOSSIBLE` — cannot be fixed (missing proprietary tools, fundamental incompatibility)"""

    # Use ClaudeSDKClient for meta-fix session (separate from main debug session)
    options = ClaudeAgentOptions(
        allowed_tools=["Read", "Edit"],  # Only need to read and edit the debugger file
        disallowed_tools=["Bash", "Write", "Task", "WebFetch", "WebSearch"],  # Focused scope
        permission_mode="acceptEdits",
        cwd=cwd,
        max_turns=10,
    )

    print(f"\n{'═'*70}")
    print("CANNOT_FIX: Claude is attempting to fix fixmyrepo_debugger.py...")
    print(f"{'═'*70}\n")

    fixed = False
    impossible = False

    async with ClaudeSDKClient(options=options) as meta_client:
        await meta_client.query(prompt)

        async for message in meta_client.receive_response():
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        text = block.text
                        print(text)

                        if "FIXED_DEBUGGER" in text.upper():
                            fixed = True
                        if "IMPOSSIBLE" in text.upper():
                            impossible = True

            if isinstance(message, ResultMessage):
                if message.is_error:
                    print(f"Claude encountered an error: {message.result}")

    return fixed and not impossible

def sync_packages_to_result1() -> bool:
    import re
    import ast
    import json

    debugger_path = Path(__file__).resolve()

    # Find result1.json path: workspace is {project_root}/workspaces/{repo}/
    # result1.json is at {project_root}/fixmyrepo/results/orch1/sbloop_result1_{repo}.json
    workspace_dir = debugger_path.parent
    project_root = workspace_dir.parent.parent
    result1_path = project_root / "fixmyrepo" / "results" / "orch1" / f"sbloop_result1_{REPO_NAME}.json"

    if not result1_path.exists():
        print(f"Warning: result1.json not found at {result1_path}")
        return False

    try:
        # Extract current PIP_PACKAGES from this debugger file
        debugger_content = debugger_path.read_text()
        match = re.search(r'^PIP_PACKAGES\s*=\s*(\[.*?\])', debugger_content, re.MULTILINE | re.DOTALL)
        if not match:
            print("Warning: Could not find PIP_PACKAGES in debugger file")
            return False

        # Parse the list (handle multiline)
        pip_packages_str = match.group(1)
        # Clean up for ast.literal_eval
        pip_packages_str = pip_packages_str.replace('\n', '').replace('  ', ' ')
        current_packages = ast.literal_eval(pip_packages_str)

        # Load result1.json
        result1 = json.loads(result1_path.read_text())
        original_packages = result1.get("pip_packages", [])

        # Find new packages
        original_set = set(original_packages)
        new_packages = [p for p in current_packages if p not in original_set]

        if not new_packages:
            return False

        # Add new packages to result1
        result1["pip_packages"] = current_packages
        result1_path.write_text(json.dumps(result1, indent=2))

        print(f"\n{'─'*70}")
        print(f"✓ Synced {len(new_packages)} new package(s) to result1.json:")
        for pkg in new_packages:
            print(f"  + {pkg}")
        print(f"{'─'*70}\n")

        return True

    except Exception as e:
        print(f"Warning: Failed to sync packages to result1.json: {e}")
        return False

def rerun_from_scratch(args_list: List[str]) -> int:
    print(f"\n{'═'*70}")
    print("RE-RUNNING FROM SCRATCH (rebuilding image)...")
    print(f"{'═'*70}\n")

    cmd = ["uv", "run", "python", __file__] + args_list
    print(f"Running: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode

# MAIN AUTONOMOUS DEBUG LOOP

async def autonomous_debug_loop(

    structure1_path: str,

    structure2_path: str,

    mol_path: str,

    mm_path: str,

    ter_path: str,

    TMscore_path: str,

    byresi_path: str,

    I_path: str,

    i_path: str,

    m_path: str,

    d_path: str,

    u_path: str,

    L_path: str,

    o_path: str,

    rasmol_path: str,

    chimerax_path: str,

    do_path: str,

    a_path: str,

    fast_path: str,

    se_path: str,

    v_path: str,

    seq_path: str,

    cp_path: str,

    dir_path: str,

    dir1_path: str,

    dir2_path: str,

    suffix_path: str,

    atom_path: str,

    split_path: str,

    outfmt_path: str,

    TMcut_path: str,

    mirror_path: str,

    het_path: str,

    full_path: str,

    infmt1_path: str,

    infmt2_path: str,

    chainmap_path: str,

    chain1_path: str,

    chain2_path: str,

    model1_path: str,

    model2_path: str,

    output_name: str = "alignment_results.txt",

) -> Dict[str, Any]:
    """
    Main autonomous debug loop.

    Flow:
    ┌─────────────────────────────────────────────────────────────────┐
    │  1. Create sandbox (keep alive for all attempts)                │
    │  2. Create Claude client (session continuity for all fixes)     │
    │  3. Upload inputs & ensure checkpoint                           │
    │  4. Run prediction                                              │
    │     ├─ SUCCESS → Download output, return                        │
    │     └─ FAILURE → Send to Claude                                 │
    │         ├─ FIXED → Sync changes, goto 4                         │
    │         └─ CANNOT_FIX → Return for meta-fix                     │
    │  5. Repeat until success or max retries                         │
    └─────────────────────────────────────────────────────────────────┘

    IMPORTANT: Uses ClaudeSDKClient for session continuity. Claude remembers
    all previous fix attempts, making debugging more efficient.

    Returns:
        Dict with:
        - success: bool
        - attempts: int
        - needs_rebuild: bool (if CANNOT_FIX occurred)
        - last_stdout/last_stderr: str (if failed)
    """

    manager = ModalSandboxManager()
    cwd = str(Path(__file__).parent.resolve())

    # Create outputs directory for downloaded results
    outputs_dir = Path(cwd) / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Configure Claude client for the debugging session
    # Session continuity: Claude remembers previous fix attempts
    client_options = ClaudeAgentOptions(
        allowed_tools=["Read", "Edit", "Write", "Glob", "Grep", "Bash"],
        disallowed_tools=["Task", "WebFetch", "WebSearch"],  # Focus on local fixes
        permission_mode="acceptEdits",
        cwd=cwd,
        max_turns=15,
    )

    try:
        # ─── SETUP ───
        manager.create()  # Uses SANDBOX_TIMEOUT_MINUTES from config
        checkpoint_path = manager.ensure_checkpoint("")

        print("\nUploading input files...")
        remote_inputs = manager.upload_inputs(

            structure1=structure1_path,

            structure2=structure2_path,

            mol=mol_path,

            mm=mm_path,

            ter=ter_path,

            TMscore=TMscore_path,

            byresi=byresi_path,

            I=I_path,

            i=i_path,

            m=m_path,

            d=d_path,

            u=u_path,

            L=L_path,

            o=o_path,

            rasmol=rasmol_path,

            chimerax=chimerax_path,

            do=do_path,

            a=a_path,

            fast=fast_path,

            se=se_path,

            v=v_path,

            seq=seq_path,

            cp=cp_path,

            dir=dir_path,

            dir1=dir1_path,

            dir2=dir2_path,

            suffix=suffix_path,

            atom=atom_path,

            split=split_path,

            outfmt=outfmt_path,

            TMcut=TMcut_path,

            mirror=mirror_path,

            het=het_path,

            full=full_path,

            infmt1=infmt1_path,

            infmt2=infmt2_path,

            chainmap=chainmap_path,

            chain1=chain1_path,

            chain2=chain2_path,

            model1=model1_path,

            model2=model2_path,

        )

        attempt = 0

        # ─── CAPTURE DEBUGGER STATE FOR SELF-EDIT DETECTION ───
        # If Claude edits this debugger file itself (e.g., _build_command),
        # we must restart the process to pick up the changes.
        # Python modules are loaded once - methods in memory won't auto-update.
        debugger_file = Path(__file__)
        debugger_mtime_before = debugger_file.stat().st_mtime

        # ─── MAIN LOOP WITH CLAUDE SESSION ───
        # Using ClaudeSDKClient maintains conversation history across fix attempts
        async with ClaudeSDKClient(options=client_options) as claude_client:
            while attempt < MAX_RETRIES:
                attempt += 1

                result = manager.run_prediction(
                    remote_inputs=remote_inputs,
                    checkpoint_path=checkpoint_path,
                    output_name=output_name,

                )

                if result.success:
                    print(f"\n{'═'*70}")
                    print(f"✓ SUCCESS on attempt {attempt}!")
                    print(f"{'═'*70}\n")

                    # Download outputs to fixmyrepo/outputs/ directory
                    downloaded = manager.download_outputs(output_name, local_dir=outputs_dir)
                    return {
                        "success": True,
                        "attempts": attempt,
                        "outputs": [str(p) for p in downloaded],
                    }

                # ─── ERROR: Let Claude fix it ───
                print(f"\n{'═'*70}")
                print(f"✗ FAILED (attempt {attempt}/{MAX_RETRIES})")
                print(f"{'═'*70}")

                if attempt >= MAX_RETRIES:
                    print("Max retries reached.")
                    break

                # Pass the client and manager for session continuity and runtime installs
                fix_result = await fix_error_with_claude(
                    claude_client, result.stdout, result.stderr, attempt, manager
                )

                if fix_result == "RUNTIME_INSTALLED":
                    # RUNTIME_INSTALLED: Package installed in sandbox (no rebuild!)
                    # Re-run prediction immediately without incrementing attempt
                    print("\n" + "─"*50)
                    print("RUNTIME_INSTALLED: Package installed in sandbox.")
                    print("Re-running prediction immediately (no rebuild)...")
                    print("─"*50 + "\n")
                    # Don't increment attempt - this was a quick fix
                    attempt -= 1  # Counter increment at start of loop, so decrement here
                    continue

                if fix_result == "NEEDS_REBUILD":
                    print("\n" + "═"*70)
                    print("NEEDS_REBUILD: Claude added packages that require image rebuild.")
                    print("Exiting so orchestration3 can rebuild the sandbox image.")
                    print("═"*70 + "\n")

                    # Return special status to trigger rebuild in orchestration3
                    return {
                        "success": False,
                        "attempts": attempt,
                        "needs_rebuild": True,
                        "last_stdout": result.stdout,
                        "last_stderr": result.stderr,
                    }

                if not fix_result:
                    print("\n" + "═"*70)
                    print("CANNOT_FIX: Claude cannot fix this error in the runtime sandbox.")
                    print("This is likely an environment/image issue.")
                    print("═"*70 + "\n")

                    # Return special status to trigger meta-fix
                    return {
                        "success": False,
                        "attempts": attempt,
                        "needs_rebuild": True,
                        "last_stdout": result.stdout,
                        "last_stderr": result.stderr,
                    }

                # ─── CHECK FOR DEBUGGER SELF-EDIT ───
                # If Claude edited this debugger file itself (e.g., _build_command, INPUTS),
                # we must restart the entire process to pick up the changes.
                # Python modules are loaded once - methods in memory won't auto-update.
                debugger_mtime_after = debugger_file.stat().st_mtime
                if debugger_mtime_after != debugger_mtime_before:
                    print("\n" + "═"*70)
                    print("DEBUGGER SELF-EDIT DETECTED")
                    print("The debugger's own code was modified (e.g., _build_command).")
                    print("Restarting process to load the fixed code...")
                    print("═"*70 + "\n")

                    # Terminate current sandbox before restart
                    manager.terminate()

                    # Restart with original CLI args - new process loads fixed code
                    exit_code = rerun_from_scratch(sys.argv[1:])
                    sys.exit(exit_code)

                # ─── SYNC FIXES AND RETRY ───
                print("\nSyncing local changes to sandbox...")
                manager.sync_local_changes()

                # ─── RELOAD INPUTS FROM DISK ───
                # Claude may have edited INPUTS in the file (e.g., removed invalid flags)
                # We must reload to use the corrected flags in the next run_prediction()
                global INPUTS
                try:
                    import ast
                    import re as reload_re
                    with open(__file__, 'r') as f:
                        file_content = f.read()
                    inputs_match = reload_re.search(
                        r'^INPUTS\s*=\s*(\[.*?^\])',
                        file_content,
                        reload_re.MULTILINE | reload_re.DOTALL
                    )
                    if inputs_match:
                        new_inputs = ast.literal_eval(inputs_match.group(1))
                        INPUTS = new_inputs
                        print(f"  Reloaded INPUTS from disk ({len(INPUTS)} inputs)")
                        # Also rebuild remote_inputs to match new INPUTS structure
                        new_remote_inputs = {}
                        for inp in INPUTS:
                            name = inp["name"]
                            if name in remote_inputs:
                                new_remote_inputs[name] = remote_inputs[name]
                        remote_inputs = new_remote_inputs
                        print(f"  Updated remote_inputs: {list(remote_inputs.keys())}")
                except Exception as e:
                    print(f"  Warning: Could not reload INPUTS from disk: {e}")

                print("Re-running prediction with fixes...\n")

        return {"success": False, "attempts": attempt, "needs_rebuild": False}

    finally:
        # ─── CLEANUP ───
        # Note: Cache volume (HF models, pip wheels) is auto-persisted when sandbox terminates.
        # Modal Volumes in Sandboxes don't support commit()/reload() from the local SDK client.
        manager.terminate()

# CLI ENTRY POINT

def main():
    parser = argparse.ArgumentParser(
        description=f"Autonomous debugger for {REPO_NAME}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
    uv run python fixmyrepo_debugger.py structure1.pdb structure2.pdb

Available checkpoints:
        """
    )

    # Input arguments - dynamically generated from INPUTS at runtime
    # This respects any edits Claude made to the INPUTS array (e.g., flag name fixes)
    # IMPORTANT: Handle argument types differently:
    # - BOOL args (input_type == "bool"): use action="store_true", never include value
    # - Positional args (flag == ""): use the NAME, no required= (positional is always required)
    # - FLAG args (flag == "--name"): use the FLAG with required= parameter
    for inp in INPUTS:
        arg_name = inp["name"].replace("-", "_")
        input_type = inp.get("input_type", "")
        flag = inp.get("flag", "")
        description = inp.get("description", "")
        required = inp.get("required", False)
        default = inp.get("default")

        if input_type == "bool":
            # BOOLEAN FLAG: store_true - flag only, no value
            if flag:  # Only add if flag is not empty
                parser.add_argument(
                    flag,
                    dest=arg_name,
                    action="store_true",
                    default=bool(default) if default else False,
                    help=description
                )
            # else: bool without flag - skip (can't be a positional bool)
        elif flag:
            # FLAG argument: --flag value
            add_kwargs = {"dest": arg_name, "help": description}
            if required:
                add_kwargs["required"] = True
            elif default is not None:
                add_kwargs["default"] = str(default)
            else:
                add_kwargs["default"] = None
            parser.add_argument(flag, **add_kwargs)
        else:
            # POSITIONAL argument: just the name
            parser.add_argument(inp["name"], help=description)

    # Output arguments
    parser.add_argument("--output", default="alignment_results.txt", help="Output filename")


    # Checkpoint selection (skip if no checkpoints available)


    # Debug loop configuration
    parser.add_argument("--max_retries", type=int, default=10, help="Max fix attempts per run")
    parser.add_argument("--max_rebuilds", type=int, default=3, help="Max image rebuilds for CANNOT_FIX")
    parser.add_argument("--_rebuild_count", type=int, default=0, help=argparse.SUPPRESS)

    args = parser.parse_args()

    global MAX_RETRIES
    MAX_RETRIES = args.max_retries

    # ─── RUN DEBUG LOOP ───
    result = asyncio.run(autonomous_debug_loop(

        structure1_path=args.structure1,

        structure2_path=args.structure2,

        mol_path=args.mol,

        mm_path=args.mm,

        ter_path=args.ter,

        TMscore_path=args.TMscore,

        byresi_path=args.byresi,

        I_path=args.I,

        i_path=args.i,

        m_path=args.m,

        d_path=args.d,

        u_path=args.u,

        L_path=args.L,

        o_path=args.o,

        rasmol_path=args.rasmol,

        chimerax_path=args.chimerax,

        do_path=args.do,

        a_path=args.a,

        fast_path=args.fast,

        se_path=args.se,

        v_path=args.v,

        seq_path=args.seq,

        cp_path=args.cp,

        dir_path=args.dir,

        dir1_path=args.dir1,

        dir2_path=args.dir2,

        suffix_path=args.suffix,

        atom_path=args.atom,

        split_path=args.split,

        outfmt_path=args.outfmt,

        TMcut_path=args.TMcut,

        mirror_path=args.mirror,

        het_path=args.het,

        full_path=args.full,

        infmt1_path=args.infmt1,

        infmt2_path=args.infmt2,

        chainmap_path=args.chainmap,

        chain1_path=args.chain1,

        chain2_path=args.chain2,

        model1_path=args.model1,

        model2_path=args.model2,

        output_name=args.output,

    ))

    if result["success"]:
        # Sync any packages that were added during debugging to result1.json
        sync_packages_to_result1()

        print(f"\n✓ Completed successfully in {result['attempts']} attempt(s).")
        print(f"Outputs: {', '.join(result.get('outputs', []))}")
        sys.exit(0)

    # ─── HANDLE NEEDS_REBUILD: Rebuild image with new packages ───
    if result.get("needs_rebuild", False):
        rebuild_count = args._rebuild_count

        if rebuild_count >= args.max_rebuilds:
            print(f"\n{'═'*70}")
            print(f"MAX REBUILDS REACHED ({args.max_rebuilds})")
            print("The environment/image issue could not be resolved.")
            print("Manual intervention required.")
            print(f"{'═'*70}\n")
            sys.exit(1)

        print(f"\nAttempting to fix fixmyrepo_debugger.py (rebuild {rebuild_count + 1}/{args.max_rebuilds})...")

        cwd = str(Path(__file__).parent.resolve())
        fixed = asyncio.run(fix_fixmyrepo_debugger_itself(
            result.get("last_stdout", ""),
            result.get("last_stderr", ""),
            cwd
        ))

        if fixed:
            print("\nfixmyrepo_debugger.py was modified. Re-running from scratch...")

            # RELOAD INPUTS FROM EDITED FILE
            # Claude may have edited the INPUTS array (e.g., fixed flag names).
            # The in-memory INPUTS is stale - we must reload from disk.
            import ast
            import re as reload_re

            updated_inputs = INPUTS  # Fallback to in-memory if reload fails
            old_inputs = INPUTS  # Keep reference to old inputs for value mapping

            try:
                with open(__file__, 'r') as f:
                    file_content = f.read()

                # Parse INPUTS = [...] from the edited file
                # Match multiline list definition
                inputs_match = reload_re.search(
                    r'^INPUTS\s*=\s*(\[.*?^\])',
                    file_content,
                    reload_re.MULTILINE | reload_re.DOTALL
                )
                if inputs_match:
                    updated_inputs = ast.literal_eval(inputs_match.group(1))
                    print(f"  Reloaded INPUTS from disk ({len(updated_inputs)} inputs)")
            except Exception as e:
                print(f"  Warning: Could not reload INPUTS from disk: {e}")
                print(f"  Using in-memory INPUTS (may have stale flags)")

            # BUILD RERUN_ARGS WITH UPDATED FLAGS + OLD VALUES
            # Strategy: Map by INDEX (assume input order is preserved)
            # - Use NEW flags from updated_inputs
            # - Use OLD values from args (which were parsed with old argparse)
            rerun_args = []

            # Build old name -> value mapping from current args
            old_values = {}
            for inp in old_inputs:
                old_name = inp["name"].replace("-", "_")
                old_values[old_name] = getattr(args, old_name, None)

            # First, add positional args IN ORDER (just values, no flags)
            for i, inp in enumerate(updated_inputs):
                if not inp.get("flag"):
                    # Try to get value by index from old inputs
                    if i < len(old_inputs):
                        old_name = old_inputs[i]["name"].replace("-", "_")
                        value = old_values.get(old_name)
                    else:
                        # New input added - try by new name
                        new_name = inp["name"].replace("-", "_")
                        value = getattr(args, new_name, None)

                    if value is not None:
                        rerun_args.append(str(value))

            # Then, add flag args (--flag value pairs) using NEW flags
            for i, inp in enumerate(updated_inputs):
                flag = inp.get("flag")
                if flag:
                    # Try to get value by index from old inputs
                    if i < len(old_inputs):
                        old_name = old_inputs[i]["name"].replace("-", "_")
                        value = old_values.get(old_name)
                    else:
                        # New input added - try by new name
                        new_name = inp["name"].replace("-", "_")
                        value = getattr(args, new_name, None)

                    if value is not None:
                        # Handle boolean flags differently (store_true)
                        if inp.get("input_type") == "bool":
                            if value:  # Only add flag if True
                                rerun_args.append(flag)
                        else:
                            rerun_args.extend([flag, str(value)])

            # Add standard args
            rerun_args.extend([
                "--output", args.output,

                "--max_retries", str(args.max_retries),
                "--max_rebuilds", str(args.max_rebuilds),
                "--_rebuild_count", str(rebuild_count + 1),
            ])

            exit_code = rerun_from_scratch(rerun_args)
            sys.exit(exit_code)
        else:
            print("\nClaude could not fix fixmyrepo_debugger.py. Manual intervention required.")
            sys.exit(1)

    print(f"\n✗ Failed after {result['attempts']} attempt(s).")
    sys.exit(1)

if __name__ == "__main__":
    main()
