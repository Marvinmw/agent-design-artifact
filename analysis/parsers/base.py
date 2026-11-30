"""
Base parser classes and shared data structures.
"""

import json
import re
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ActionType(Enum):
    """Classification of bash actions."""
    EXPLORATION = "exploration"      # cat, grep, find, ls, head, tail, etc.
    MODIFICATION = "modification"    # sed, patch, heredoc, echo > file, etc.
    TEST = "test"                    # pytest, python -m test, etc.
    NAVIGATION = "navigation"        # cd, pwd
    UTILITY = "utility"              # git, pip, python (non-test)
    UNKNOWN = "unknown"


@dataclass
class Turn:
    """One agent step: input → LLM → action → observation.

    Fields:
        turn_id:        0-indexed sequence number within the trajectory.
        input:          What was fed to the LLM for this step (previous observation,
                        user message, or initial prompt).  Empty if unavailable.
        response:       Full raw LLM response text before parsing.  Empty if unavailable.
        thought:        Extracted reasoning / chain-of-thought from response.
        action:         Extracted command or tool call from response.
        observation:    Environment feedback after executing the action.
        action_type:    Classified action category.
        execution_time: Wall-clock seconds for this action (0 if N/A).
        agent_phase:    For multi-agent systems, which phase produced this turn
                        (e.g. "context_retrieval", "patching").  Empty if single-agent.
    """
    turn_id: int
    # LLM input
    input: str = ""
    # LLM output
    response: str = ""
    thought: str = ""
    action: str = ""
    # Environment feedback
    observation: str = ""
    # Classification
    action_type: ActionType = ActionType.UNKNOWN
    execution_time: float = 0.0
    agent_phase: str = ""

    def to_dict(self) -> Dict:
        d = asdict(self)
        d['action_type'] = self.action_type.value
        # Omit empty optional fields to keep output compact
        for key in ('input', 'response', 'agent_phase'):
            if not d.get(key):
                d.pop(key, None)
        if d.get('execution_time', 0) == 0:
            d.pop('execution_time', None)
        return d


@dataclass
class Trajectory:
    """Complete agent session for one SWE-bench instance.

    Fields:
        instance_id:   SWE-bench issue ID (e.g. "django__django-14493").
        model_name:    Model/agent configuration name.
        dataset:       Dataset subset ("bash-only" or "verified").
        prompt:        Task/issue description given to the agent.
        system_prompt: System-level instructions (framework prompt).
        turns:         Sequential think-act-observe cycles.
        patch:         Final generated diff.
        resolved:      Whether the patch passes tests.
        exit_status:   How the session ended ("submitted"/"timeout"/"error"/"").
        cost:          API cost in USD (0 if N/A).
        api_calls:     Number of LLM API calls (0 if N/A).
        duration:      Total wall-clock seconds (0 if N/A).
        format_type:   Which parser format was used.
        metadata:      Extra format-specific data.
    """
    # Identity
    instance_id: str
    model_name: str
    subset: str
    # Task input
    prompt: str = ""
    system_prompt: str = ""
    # Agent process
    turns: List[Turn] = field(default_factory=list)
    # Task output
    patch: str = ""
    resolved: bool = False
    exit_status: str = ""
    # Resources
    cost: float = 0.0
    api_calls: int = 0
    duration: float = 0.0
    # Parser info
    format_type: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        d = asdict(self)
        d['turns'] = [t.to_dict() for t in self.turns]
        # Omit empty optional fields
        for key in ('prompt', 'system_prompt', 'metadata', 'exit_status',
                     'patch'):
            if not d.get(key):
                d.pop(key, None)
        for key in ('cost', 'api_calls', 'duration'):
            if d.get(key, 0) == 0:
                d.pop(key, None)
        return d

    @property
    def num_turns(self) -> int:
        return len(self.turns)

    @property
    def exploration_ratio(self) -> float:
        if not self.turns:
            return 0.0
        exploration_count = sum(1 for t in self.turns if t.action_type == ActionType.EXPLORATION)
        return exploration_count / len(self.turns)


class ActionClassifier:
    """Classifies bash commands and SWE-Agent commands into action types."""

    # SWE-Agent specific commands
    SWEAGENT_EXPLORATION = [
        r'^open\s', r'^scroll_down\b', r'^scroll_up\b', r'^goto\s',
        r'^search_dir[\s(]', r'^search_file[\s(]', r'^find_file[\s(]',
        r'^view\s', r'^view$',  # view command from str_replace_editor
        r'^file_editor:\s*view',  # file_editor view command
        r'^view_file\b', r'^open_file\b',  # Generic tool names
        r'^search\b', r'^search_code\b',  # Generic search
        r'^search_method\b', r'^search_class\b', r'^search_method_in_file\b',  # AutoCodeRover
        r'^search_code_in_file\b', r'^search_method_in_class\b',  # AutoCodeRover
        r'^grep_search\b',  # AIME/generic
        r'^codebase_search\b',  # AIME
        r'^view_range\s',  # AIME str_replace_editor view_range
        r'^analyze\s+code\b', r'^analyze_code\b',  # Analysis tools
        r'^read_file\b',  # Generic file read
    ]
    SWEAGENT_MODIFICATION = [
        r'^edit\s+\d+:\d+', r'^create\s', r'^str_replace\s', r'^insert\s',
        r'^str_replace_editor:', r'^write\s',
        r'^edit_file\b',  # Generic edit
        r'^create_file\b', r'^write_file\b',  # Generic create
        r'^generate\s+patch\b', r'^generate_patch\b',  # Patch generation
        r'^apply_patch\s',  # mini-swe-agent patch command
    ]
    SWEAGENT_UTILITY = [
        r'^submit\b', r'^exit_cost\b', r'^exit\b',
    ]

    # Non-bash structured formats (JSON tool calls, etc.)
    STRUCTURED_EXPLORATION = [
        r'^\{"command":\s*"view"',  # Honeycomb JSON format
        r'^\{"command":\s*"search"',
        r'^\{"command":\s*"cat"',
        r'^\{"command":\s*"find"',
        r'^\{"command":\s*"grep"',
        r'^\{"command":\s*"READ-FILE"',  # Honeycomb
        r'^\{"command":\s*"GET-FILE-SKELETON"',  # Honeycomb
        r'^READ-FILE\b',  # Honeycomb (bare)
        r'^GET-FILE-SKELETON\b',  # Honeycomb (bare)
        r'^FILETOOL_OPEN_FILE\b',  # Composio
        r'^FILETOOL_GIT_REPO_TREE\b',  # Composio
        r'^get_repo_structure\b',  # Blackbox
        r'^get_repository_file_tree_',  # EPAM
        r'^search_code_repo_',  # EPAM
        r'^list_directory_',  # EPAM
        # JSON code-block prefixed Honeycomb commands (exploration)
        r'^json\s*\n\s*\{\s*"command":\s*"(?:READ-FILE|GET-FILE-SKELETON|view|search|cat|find|grep)"',
    ]
    STRUCTURED_MODIFICATION = [
        r'^\{"command":\s*"edit"',  # Honeycomb JSON format
        r'^\{"command":\s*"str_replace"',
        r'^\{"command":\s*"create"',
        r'^\{"command":\s*"CREATE-FILE"',  # Honeycomb
        r'^\{"command":\s*"STAGE-COMPLETE-WRITE"',  # Honeycomb
        r'^\{"command":\s*"COMMIT-WRITE-TRANSACTION"',  # Honeycomb
        r'^\{"command":\s*"STAGE-REPLACE-WRITE"',  # Honeycomb
        r'^\{"command":\s*"STAGE-INSERT-WRITE"',  # Honeycomb
        r'^\{"command":\s*"STAGE-DELETE-WRITE"',  # Honeycomb
        r'^CREATE-FILE\b',  # Honeycomb (bare)
        r'^CREATE-DIRECTORY\b',  # Honeycomb (bare)
        r'^STAGE-COMPLETE-WRITE\b',  # Honeycomb (bare)
        r'^COMMIT-WRITE-TRANSACTION\b',  # Honeycomb (bare)
        r'^STAGE-REPLACE-WRITE\b',  # Honeycomb (bare)
        r'^STAGE-INSERT-WRITE\b',  # Honeycomb (bare)
        r'^STAGE-DELETE-WRITE\b',  # Honeycomb (bare)
        r'^EDIT FILE\b',  # Composio
        r'^FILETOOL_GIT_PATCH\b',  # Composio
        r'^PATCH COMPLETED\b',  # Composio
        r'^ANALYZE CODE\b',  # Composio (modifies)
        r'^diff_update_file_tool\b',  # EPAM
        r'^DIFF_STRING\s*=',  # Blackbox DIFF format
        # JSON code-block prefixed Honeycomb commands (modification)
        r'^json\s*\n\s*\{?\s*"command":\s*"(?:CREATE-FILE|STAGE-COMPLETE-WRITE|COMMIT-WRITE-TRANSACTION|STAGE-REPLACE-WRITE|STAGE-INSERT-WRITE|STAGE-DELETE-WRITE|edit|str_replace|create)"',
        # A stage that writes a test file is a modification. Running the test is a test action.
        r'^(?:generate|create|write)_\w*test\w*\b',
    ]
    STRUCTURED_UTILITY = [
        r'^\{"command":\s*"CHOOSE-PLAN"',  # Honeycomb
        r'^\{"command":\s*"SUCCESS"',  # Honeycomb
        r'^CHOOSE-PLAN\b',  # Honeycomb (bare)
        r'^SUCCESS\b',  # Honeycomb (bare)
        r'^ABORT-WRITE-TRANSACTION\b',  # Honeycomb (bare)
        r'^EXECUTE-SHELL-COMMAND\b',  # Honeycomb (bare)
        r'^FAILURE\b',  # Honeycomb (bare)
        # JSON code-block prefixed Honeycomb commands (utility)
        r'^json\s*\n\s*\{?\s*"command":\s*"(?:CHOOSE-PLAN|SUCCESS|EXECUTE-SHELL-COMMAND|ABORT-WRITE-TRANSACTION|FAILURE)"',
    ]
    STRUCTURED_TEST = [
        r'^\{"command":\s*"(?:pytest|test|run_test)"',
        r'^run\s+test\b',
        r'^run_test\b',
    ]

    # XML function-call format (frogboss, frogmini, entroPO, OpenHands)
    XML_FUNC_EXPLORATION = [
        r'<function=file_editor>.*?<parameter=command>view',
        r'<function=search>',
        r'<function=str_replace_editor>.*?<parameter=command>view',
    ]
    XML_FUNC_MODIFICATION = [
        r'<function=file_editor>.*?<parameter=command>(?:create|str_replace|insert)',
        r'<function=str_replace_editor>.*?<parameter=command>(?:create|str_replace|insert)',
    ]
    XML_FUNC_BASH = [
        r'<function=execute_bash>',
    ]

    # Newline-separated tool format (tools_claude models)
    NEWLINE_TOOL_EXPLORATION = [
        r'^command:\s*\n\s*view\b',
        r'^command:\s*view\b',
    ]
    NEWLINE_TOOL_MODIFICATION = [
        r'^command:\s*\n\s*(?:str_replace|create)\b',
        r'^command:\s*(?:str_replace|create)\b',
    ]

    # Colon-dict format (bloop, trae, epam)
    COLON_DICT_EXPLORATION = [
        r"^str_replace_based_edit_tool:\s*\{.*'command':\s*'view'",
        r'^str_replace_based_edit_tool:\s*\{.*"command":\s*"view"',
    ]
    COLON_DICT_MODIFICATION = [
        r"^str_replace_based_edit_tool:\s*\{.*'command':\s*'(?:create|str_replace|insert)'",
        r'^str_replace_based_edit_tool:\s*\{.*"command":\s*"(?:create|str_replace|insert)"',
    ]
    COLON_DICT_BASH = [
        r"^bash:\s*\{.*'command':\s*'",
        r'^bash:\s*\{.*"command":\s*"',
    ]

    # CamelCase tool names (enginelabs)
    CAMELCASE_EXPLORATION = [
        r'^searchDirectory:', r'^searchFile:', r'^searchFiles:',
        r'^readFile:', r'^ReadFile:',
    ]
    CAMELCASE_MODIFICATION = [
        r'^writeFile:', r'^WriteFile:', r'^editFile:', r'^EditFile:',
    ]
    CAMELCASE_UTILITY = [
        r'^sendShellInput:', r'^runCommand:', r'^RunCommand:',
    ]

    # Bash exploration commands
    EXPLORATION_PATTERNS = [
        r'^cat\s', r'^head\s', r'^tail\s', r'^grep\s', r'^find\s',
        r'^ls\b', r'^tree\b', r'^wc\s', r'^file\s', r'^stat\s',
        r'^diff\s', r'^less\s', r'^more\s', r'^nl\s',
        r'^awk\s.*\{print', r'^python.*-c.*print',
        r'^echo\s+\$', r'^sed\s+-n', r"^sed\s+'[0-9]+,?[0-9]*p'",
        r'^rg\s', r'^ag\s', r'^ack\s',
        r'^python3?\s+(?:read_file|view_file)\.py\b',
    ]

    # Bash modification commands
    MODIFICATION_PATTERNS = [
        r'^sed\s+-i', r'^sed\s.*-i', r"^cat\s*<<",
        r'^echo\s.*>\s', r'^printf\s.*>\s', r'^patch\s',
        r'^tee\s', r'^mv\s', r'^cp\s', r'^rm\s',
        r'^mkdir\s', r'^touch\s', r'^chmod\s', r'^>\s',
        r'^python.*open\(.*,\s*["\']w',
        r'^ed\s',  # ed editor
        r'^perl\s+.*-[p0-9]*i',  # perl inline editing (-i, -pi, -0777 -i)
        r'^\(\s*cat\s+<<',  # subshell cat heredoc: ( cat <<'PATCH'
        r'^\{\s*head\b.*;\s*cat\s+<<',  # brace-group head+cat heredoc
        r'^\(\s*tee\s.*<<',  # subshell tee heredoc
        r"^awk\s+'",  # awk with inline program (file rewriting)
        r'^python3?\s+write_file\.py\b',
        r'^apply_patch<<',
        # Match direct writes through redirection. Exclude pipelines.
        r'^(?:cat|tee|printf)\b[^|<>\n]*>\s*\S+',
    ]

    # Test commands
    TEST_PATTERNS = [
        r'^pytest\b', r'^py\.test\b', r'^python\s+-m\s+pytest',
        r'^python\s+-m\s+test', r'^python\s+-m\s+unittest',
        r'^python.*test.*\.py', r'^python3?\s+reproduce',
        r'^python3?\s+debug', r'^python3?\s+verify',
        r'^python3?\s+check', r'^python3?\s+final_verification',
        r"^python3?\s+.*?-\s+<<",  # python [-W error] - << 'PY' heredoc scripts
        r'^python\s+-m\s+compileall\b',  # py_compile / compileall syntax check
        r'^tox\b', r'^make\s+test', r'^./runtests',
        r'^(?:PYTHONPATH|PYTHONWARNINGS)=\S+\s+(?:\S+=\S+\s+)*python',  # PYTHONPATH/PYTHONWARNINGS=... python
        r'^DJANGO_SETTINGS_MODULE=\S+\s+python',
        r'^./tests/runtests\.py\b', r'^tests/runtests\.py\b',
        r'^python\s+-m\s+django\s+test',  # Django test runner
        r'^./bin/test\b', r'^bin/test\b',  # SymPy test runner
        r'^python\s+setup\.py\s+test',  # setup.py test
        r'^python\s+-m\s+py_compile',  # py_compile syntax check
        r'^DJANGO_SETTINGS_MODULE=\S+\s+pytest',  # Django + pytest
        r'^PYTEST_\w+=\S+\s+pytest',  # PYTEST_* env vars + pytest
        r'^timeout\s+\d+\s+pytest',  # timeout wrapper + pytest
        r'^(?:\S+=\S+\s+)+(?:django-admin|python\s+-m\s+django\s+test|pytest|py\.test)\b',
        r'^python3?\s+-c\s+["\'].*(?:ast\.parse|compile\(|pytest|unittest|django(?:\.setup)?\(|sphinx|import\s+django|from\s+django).*["\']$',
        # Match reproduction scripts invoked from the current directory or by path.
        r'^(?:bash|sh|zsh)\s+\S*repro\w*\.sh\b',
        r'^python3?\s+\S*repro\w*\.py\b',
        r'^\./\S*repro\w*\.(?:sh|py)\b',
    ]

    # Navigation commands
    NAVIGATION_PATTERNS = [
        r'^cd\s', r'^pwd\b', r'^pushd\s', r'^popd\b',
    ]

    # Utility commands
    UTILITY_PATTERNS = [
        r'^git\s', r'^pip\s', r'^python\s+-m\s+pip', r'^pip3\s',
        r'^conda\s', r'^source\s', r'^\.\s', r'^export\s',
        r'^which\s', r'^type\s', r'^command\s', r'^whoami\b', r'^id\b', r'^uname\b',
        r'^echo\s+MICRO_SWE_AGENT', r'^echo\s+MINI_SWE_AGENT',  # micro/mini-swe-agent markers
        r'^python3?\s+<<',
        r'^#', r'^make\s+(?!test)', r'^black\s', r'^pylint\s',
        r'^python3?\s+.*\.py$',
        r'^python\s+manage\.py\s',  # Django management commands
        r'^./manage\.py\s',  # Django management
        r'^django-admin\s',  # Django admin
        r'^django-admin\.py\s',  # Django admin (.py variant)
        r'^sphinx-build\b',  # Sphinx documentation builder
        r'^echo\s+COMPLETE_TASK',  # livesweagent submit marker
        r'^echo\s+COMPLETE_TASK_AND_SUBMIT',  # mini-swe-agent v1.16+ submit marker
        r'^true$',  # no-op shell command
        r'^apt-get\s',  # package installation
        r'^python3?\s+--version$',  # Version check
        r'^python3?\s+edit_file\.py\b',  # livesweagent file editor
        r'^python3?\s+-c\s+',
        r'^pyreverse\b',  # Pylint UML diagrammer
        r'^PYTHONIOENCODING=',  # Env var + command
        r'^curl\s',  # curl downloads
        r'^test\s+-[defrsw]\b',  # shell test builtin
        r'^tar\s',  # tar operations
        r'^unzip\s',  # unzip operations
        r'^if\s+\[',  # shell conditionals
    ]

    @classmethod
    def _match_any(cls, action: str, patterns: list, flags=re.IGNORECASE) -> bool:
        """Check if action matches any pattern in the list."""
        for pattern in patterns:
            if re.search(pattern, action, flags):
                return True
        return False

    @classmethod
    def _extract_inner_bash(cls, action: str) -> Optional[str]:
        """Extract inner bash command from wrapper formats for sub-classification."""
        # XML: <function=execute_bash><parameter=command>CMD</parameter>
        m = re.search(r'<parameter=(?:command|cmd)>(.*?)(?:</parameter>|$)', action, re.DOTALL)
        if m:
            return m.group(1).strip()
        # execute_bash: \n <parameter=cmd>CMD
        m = re.search(r'execute_bash.*?<parameter=cmd>(.*?)(?:</parameter>|$)', action, re.DOTALL)
        if m:
            return m.group(1).strip()
        # Colon-dict bash: {'command': 'CMD'}
        m = re.search(r"^bash:\s*\{.*['\"]command['\"]\s*:\s*['\"](.+?)['\"]", action, re.DOTALL)
        if m:
            return m.group(1).strip()
        # command:\n<actual bash> (newline-separated tool format)
        m = re.match(r'^command:\s*\n(.+)', action, re.DOTALL)
        if m:
            inner = m.group(1).strip()
            # Only if it looks like a bash command (not view/str_replace keywords)
            if inner and not re.match(r'^(?:view|str_replace|create)\b', inner):
                return inner
        # SWE-Exp JSON: {"action": {"thoughts":..., "command": "CMD"}}
        m = re.search(r'"command"\s*:\s*"((?:[^"\\]|\\.)+)"', action)
        if m:
            return m.group(1).strip()
        return None

    @classmethod
    def classify(cls, action: str) -> ActionType:
        """Classify a command into an action type."""
        action = action.strip()
        if not action:
            return ActionType.UTILITY

        # ---- Phase 1: SWE-Agent commands ----
        if cls._match_any(action, cls.SWEAGENT_MODIFICATION):
            return ActionType.MODIFICATION
        if cls._match_any(action, cls.SWEAGENT_EXPLORATION):
            return ActionType.EXPLORATION
        if cls._match_any(action, cls.SWEAGENT_UTILITY):
            return ActionType.UTILITY

        # ---- Phase 2: Structured / non-bash formats ----
        if cls._match_any(action, cls.STRUCTURED_MODIFICATION):
            return ActionType.MODIFICATION
        if cls._match_any(action, cls.STRUCTURED_EXPLORATION):
            return ActionType.EXPLORATION
        if cls._match_any(action, cls.STRUCTURED_UTILITY):
            return ActionType.UTILITY
        if cls._match_any(action, cls.STRUCTURED_TEST):
            return ActionType.TEST

        # ---- Phase 3: XML function-call format ----
        if cls._match_any(action, cls.XML_FUNC_EXPLORATION, flags=re.IGNORECASE | re.DOTALL):
            return ActionType.EXPLORATION
        if cls._match_any(action, cls.XML_FUNC_MODIFICATION, flags=re.IGNORECASE | re.DOTALL):
            return ActionType.MODIFICATION
        # XML execute_bash: extract inner command
        if cls._match_any(action, cls.XML_FUNC_BASH, flags=re.IGNORECASE | re.DOTALL):
            inner = cls._extract_inner_bash(action)
            if inner:
                result = cls._classify_bash(inner)
                if result != ActionType.UNKNOWN:
                    return result
            return ActionType.UTILITY

        # ---- Phase 4: Newline-separated tool format (tools_claude) ----
        if cls._match_any(action, cls.NEWLINE_TOOL_EXPLORATION, flags=re.IGNORECASE | re.DOTALL):
            return ActionType.EXPLORATION
        if cls._match_any(action, cls.NEWLINE_TOOL_MODIFICATION, flags=re.IGNORECASE | re.DOTALL):
            return ActionType.MODIFICATION
        # command:\n<bash> - try extracting inner command
        if re.match(r'^command:\s*\n', action, re.IGNORECASE):
            inner = cls._extract_inner_bash(action)
            if inner:
                result = cls._classify_bash(inner)
                if result != ActionType.UNKNOWN:
                    return result
            return ActionType.UTILITY

        # ---- Phase 5: Colon-dict format (bloop, trae, epam) ----
        if cls._match_any(action, cls.COLON_DICT_EXPLORATION, flags=re.IGNORECASE | re.DOTALL):
            return ActionType.EXPLORATION
        if cls._match_any(action, cls.COLON_DICT_MODIFICATION, flags=re.IGNORECASE | re.DOTALL):
            return ActionType.MODIFICATION
        if cls._match_any(action, cls.COLON_DICT_BASH, flags=re.IGNORECASE | re.DOTALL):
            inner = cls._extract_inner_bash(action)
            if inner:
                result = cls._classify_bash(inner)
                if result != ActionType.UNKNOWN:
                    return result
            return ActionType.UTILITY
        # sequential_thinking
        if re.match(r'^sequential_thinking:', action, re.IGNORECASE):
            return ActionType.UTILITY

        # ---- Phase 6: CamelCase tool names (enginelabs) ----
        if cls._match_any(action, cls.CAMELCASE_EXPLORATION):
            return ActionType.EXPLORATION
        if cls._match_any(action, cls.CAMELCASE_MODIFICATION):
            return ActionType.MODIFICATION
        if cls._match_any(action, cls.CAMELCASE_UTILITY):
            return ActionType.UTILITY
        # stringReplaceEditor: check for view vs edit
        if re.match(r'^stringReplaceEditor:', action, re.IGNORECASE):
            if re.search(r"'command':\s*'view'", action) or re.search(r'"command":\s*"view"', action):
                return ActionType.EXPLORATION
            return ActionType.MODIFICATION

        # ---- Phase 7: Tool:dict format (Refact_Agent, EPAM) ----
        if re.match(r'^cat:\s*\{', action):
            return ActionType.EXPLORATION
        if re.match(r'^search_pattern\b', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        # shell: {'command': '...'} or run_command_line_tool: {'command': '...'}
        m = re.match(r'^(?:shell|run_command_line_tool):\s*\{.*?[\'"]command[\'"]\s*:\s*[\'"](.+?)(?:[\'"]|$)', action, re.DOTALL)
        if m:
            inner = m.group(1).strip()
            result = cls._classify_bash(inner)
            if result != ActionType.UNKNOWN:
                return result
            return ActionType.UTILITY
        # update_textdoc/create_textdoc: (Refact_Agent file edit)
        if re.match(r'^(?:update_textdoc|create_textdoc):\s*\{', action):
            return ActionType.MODIFICATION
        # strategic_planning/debug_script: (Refact_Agent)
        if re.match(r'^strategic_planning:\s*\{', action):
            return ActionType.EXPLORATION
        if re.match(r'^debug_script:\s*\{', action):
            return ActionType.TEST
        # pdb: {'command': '...'} (Refact_Agent debugger)
        if re.match(r'^pdb:\s*\{', action):
            return ActionType.UTILITY

        # ---- Phase 7b: nfactorial 'query //path' format ----
        if re.match(r'^query\s+//', action, re.IGNORECASE):
            return ActionType.EXPLORATION

        # ---- Phase 8: MASAI keywords ----
        if re.match(r'^READ\b', action):
            return ActionType.EXPLORATION
        if re.match(r'^LIST\b', action):
            return ActionType.EXPLORATION
        if re.match(r'^WRITE\b', action):
            return ActionType.MODIFICATION
        if re.match(r'^COMMAND\b', action):
            return ActionType.UTILITY

        # ---- Phase 9: Artemis/Lingxi project commands ----
        if re.match(r'^(?:ProjectSummary|FileList|view_directory|view_file_content|search_files_by_keywords|RecursiveGrep|FileRead|DirectoryListing|GetFileContent|GitStatus|GitDiff)\b', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        if re.match(r'^(?:FileWrite|FileEdit|ApplyPatch|CreateFile|CodeEdit|FileAdd)\b', action, re.IGNORECASE):
            return ActionType.MODIFICATION
        if re.match(r'^(?:Todo|Think|Feedback|CompleteStage)\b', action, re.IGNORECASE):
            return ActionType.UTILITY

        # ---- Phase 10: WandB programmer format ----
        if re.match(r'^editor-(?:open_module|expand_class_method|expand_function|expand_class)\b', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        if re.match(r'^(?:editor-(?:replace_(?:function|class_method|method|class)|add_class_method|add_function)|write_file)\b', action, re.IGNORECASE):
            return ActionType.MODIFICATION
        if re.match(r'^(?:task_done|add_or_update_auto_command)\b', action, re.IGNORECASE):
            return ActionType.UTILITY
        # run_command_on_head (WandB)
        m = re.match(r'^run_command_on_head\s*\{["\']command["\']\s*:\s*["\'](.+?)(?:["\']|$)', action)
        if m:
            inner = m.group(1).strip()
            result = cls._classify_bash(inner)
            if result != ActionType.UNKNOWN:
                return result
            return ActionType.UTILITY

        # ---- Phase 11: Marscode search/review functions ----
        if re.match(r'^search_(?:class|function|method|file|identifier)_in_(?:project|file)\b', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        if re.match(r'^review_file\b', action, re.IGNORECASE):
            return ActionType.EXPLORATION

        # ---- Phase 12: AutoCoderRover ----
        if re.match(r'^context_retrieval_search\b', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        # AutoCodeRover Python API commands (may have python\n prefix)
        acr_match = re.match(r'^(?:python\s*\n\s*)?(?:search_method|search_class|search_code|search_method_in_file|search_method_in_class|search_code_in_file|search_class_in_file)\s*\(', action, re.IGNORECASE)
        if acr_match:
            return ActionType.EXPLORATION
        # AutoCodeRover/generic Python reproduce scripts
        if re.match(r'^python\s*\n\s*(?:import |from |if |def |class )', action, re.IGNORECASE):
            return ActionType.TEST
        # Python code snippets shown by agent (analysis, not execution)
        if re.match(r'^python\s*\n', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        if re.search(r'<file>.*?</file>', action, re.DOTALL) and re.search(r'<original>', action, re.DOTALL):
            return ActionType.MODIFICATION

        # ---- Phase 13: Moatless dict format ----
        # Match by action_args_class or early-appearing keys
        if re.search(r'(?:ReadFileArgs|GrepToolArgs|grep_tool|ViewCodeArgs|FindClassArgs|FindCodeSnippetArgs|SemanticSearchArgs)', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        if re.search(r'(?:CreateFileArgs|CreatePythonFileArgs|create_file)', action, re.IGNORECASE) and 'read_file' not in action.lower():
            return ActionType.MODIFICATION
        if re.search(r'(?:RunPythonScriptArgs|RunTestsArgs|RunCommandArgs)', action):
            return ActionType.TEST
        if re.search(r'(?:CleanupContextArgs|ResetContextArgs)', action):
            return ActionType.UTILITY
        if re.search(r'(?:StringReplaceArgs|ApplyCodeChangeArgs|InsertLinesArgs)', action):
            return ActionType.MODIFICATION
        if re.search(r'GlobArgs', action):
            return ActionType.EXPLORATION
        # Moatless dict patterns matched by early keys (before truncation)
        if re.match(r"^\{['\"]script_path['\"]:", action):
            return ActionType.TEST
        if re.match(r"^\{['\"]file_path['\"]:", action) and 'StringReplace' not in action:
            return ActionType.EXPLORATION
        if re.match(r"^\{['\"]file_paths?['\"]:", action):
            return ActionType.UTILITY  # CleanupContext
        if re.match(r"^\{['\"]pattern['\"]:", action):
            return ActionType.EXPLORATION
        if re.match(r"^\{['\"](?:path|old_str|new_str)['\"]:", action):
            return ActionType.MODIFICATION
        if re.match(r"^\{['\"](?:directory|query)['\"]:", action):
            return ActionType.EXPLORATION

        # ---- Phase 14: sweagent_lm / codesweep space-separated format ----
        if re.match(r'^str_replace_editor\s+view\b', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        if re.match(r'^str_replace_editor\s+(?:create|str_replace|insert)\b', action, re.IGNORECASE):
            return ActionType.MODIFICATION

        # ---- Phase 15: SWE-Exp JSON format ----
        if re.match(r'^\{"action":\s*\{', action):
            inner = cls._extract_inner_bash(action)
            if inner:
                result = cls._classify_bash(inner)
                if result != ActionType.UNKNOWN:
                    return result
            return ActionType.UTILITY
        if re.match(r'^\{"thoughts":', action):
            return ActionType.UTILITY
        # SWE-Exp search actions (from sweexp_parser action_type handling)
        if re.match(r'^search_(?:Find\w+|SemanticSearch)\b', action):
            return ActionType.EXPLORATION

        # ---- Phase 16: Emergent pipeline steps ----
        if re.match(r'^enrich_issue', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        if re.match(r'^submit_patch', action, re.IGNORECASE):
            return ActionType.MODIFICATION
        if re.match(r'^(?:Attempting|run_id)', action, re.IGNORECASE):
            return ActionType.UTILITY

        # ---- Phase 16b: Cortexa stage names ----
        if re.match(r'^(?:file_retrieval|direct_prompt|localization_agent)\b', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        if re.match(r'^(?:patch_generation|test_generation)\b', action, re.IGNORECASE):
            return ActionType.MODIFICATION
        if re.match(r'^llm_judge\b', action, re.IGNORECASE):
            return ActionType.TEST

        # ---- Phase 16c: Python-wrapped tool calls (CodeShellAgent execute_ipython) ----
        # print(file_editor(command='view', ...))
        fe_match = re.match(r'^print\(file_editor\(.*?command=[\'"](\w+)', action)
        if fe_match:
            cmd = fe_match.group(1)
            if cmd == 'view':
                return ActionType.EXPLORATION
            return ActionType.MODIFICATION
        # print(execute_bash(...))
        if re.match(r'^print\(execute_bash\(', action):
            return ActionType.UTILITY
        # print(search_file(...)), print(find_file(...))
        if re.match(r'^print\((?:search_file|find_file|search_dir)\(', action):
            return ActionType.EXPLORATION
        # Bare file_editor(...) calls
        fe_bare = re.match(r'^file_editor\(.*?command=[\'"](\w+)', action)
        if fe_bare:
            cmd = fe_bare.group(1)
            if cmd == 'view':
                return ActionType.EXPLORATION
            return ActionType.MODIFICATION

        # ---- Phase 17: Standard bash patterns ----
        result = cls._classify_bash(action)
        if result != ActionType.UNKNOWN:
            return result

        # ---- Phase 17b: Bare dict format {'command': '...', 'path': '...'} (EPAM) ----
        m = re.match(r"""^\{['"]command['"]:\s*['"](.+?)(?:['"]|$)""", action)
        if m:
            cmd = m.group(1).strip()
            if cmd in ('view',):
                return ActionType.EXPLORATION
            elif cmd in ('create', 'str_replace', 'insert', 'edit'):
                return ActionType.MODIFICATION
            else:
                # Try classifying as bash (e.g., {'command': 'find ...'})
                result = cls._classify_bash(cmd)
                if result != ActionType.UNKNOWN:
                    return result
            return ActionType.UTILITY

        # ---- Phase 17c: Misc patterns ----
        # Absolute python path invocations: /opt/miniconda3/.../python script.py
        if re.match(r'^/\S+/python[23]?\s+', action):
            return ActionType.TEST
        # %pip install (IPython magic)
        if re.match(r'^%pip\s', action):
            return ActionType.UTILITY
        # /bin/bash script.sh (nfactorial)
        if re.match(r'^/bin/bash\s+\S+\.sh\b', action):
            return ActionType.TEST
        # think: (OpenHands reasoning block)
        if re.match(r'^think:', action, re.IGNORECASE):
            return ActionType.UTILITY
        # C-c / C-d keyboard interrupts (OpenHands)
        if re.match(r'^C-[cd]$', action):
            return ActionType.UTILITY
        # bash script.sh or ./script.sh (bare)
        if re.match(r'^(?:bash\s+)?\./?\S+\.sh\b', action):
            return ActionType.TEST

        # Code language prefixes for non-action snippets
        if re.match(r'^(?:html|xml|sql|css|rst)\s*\n', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        if re.match(r'^tool_code\b', action, re.IGNORECASE):
            return ActionType.UTILITY

        # ---- Phase 17e: EPAM space-separated tool names ----
        if re.match(r'^list directory\b', action, re.IGNORECASE):
            return ActionType.EXPLORATION
        if re.match(r'^str replace editor\b', action, re.IGNORECASE):
            return ActionType.MODIFICATION

        # ---- Phase 18: Fallback heuristics for common keywords ----
        action_lower = action.lower()
        first_word = action_lower.split()[0] if action_lower.split() else ''

        # Single-word or leading-keyword exploration
        if first_word in ('view', 'open', 'read', 'search', 'find', 'grep', 'cat',
                          'head', 'tail', 'ls', 'tree', 'diff', 'explore'):
            return ActionType.EXPLORATION
        # Single-word or leading-keyword modification
        if first_word in ('create', 'str_replace', 'edit', 'write', 'insert',
                          'replace', 'patch', 'modify', 'apply'):
            return ActionType.MODIFICATION
        # Test-related multi-word patterns
        if first_word in ('run', 'execute', 'reproduce'):
            second_word = action_lower.split()[1] if len(action_lower.split()) > 1 else ''
            if first_word == 'reproduce' or second_word in ('test', 'tests', 'pytest', 'unittest'):
                return ActionType.TEST
            if second_word:
                return ActionType.UTILITY
        # Utility keywords
        if first_word in ('submit', 'analyze', 'recall', 'system', 'exit',
                          'finish', 'done', 'complete', 'conclude'):
            return ActionType.UTILITY
        # conclude(...)
        if action_lower.startswith('conclude('):
            return ActionType.UTILITY

        # Check if action contains str_replace anywhere (common across many formats)
        if 'str_replace' in action_lower:
            return ActionType.MODIFICATION

        # Bash-like command buried in the action (e.g., bash -lc "...")
        m = re.match(r'^bash\s+(?:-\w+\s+)*["\'](.+)["\']', action, re.DOTALL)
        if m:
            inner = m.group(1).strip()
            result = cls._classify_bash(inner)
            if result != ActionType.UNKNOWN:
                return result
            return ActionType.UTILITY

        return ActionType.UNKNOWN

    @classmethod
    def _classify_bash(cls, action: str) -> ActionType:
        """Classify a pure bash command. Returns UNKNOWN if no pattern matches."""
        action = action.strip()
        if not action:
            return ActionType.UNKNOWN

        # Strip timeout wrapper: "timeout 300 pytest ..." -> "pytest ..."
        m = re.match(r'^timeout\s+\d+\s+(.+)', action, re.DOTALL)
        if m:
            inner = m.group(1).strip()
            result = cls._classify_bash(inner)
            if result != ActionType.UNKNOWN:
                return result

        # Strip cd/pushd/popd navigation prefix: "cd /testbed && pytest ..." -> classify "pytest ...".
        # Apply this recursively for chained directory changes. Other command prefixes
        # and remaining compound commands are classified by the usual pattern order.
        m = re.match(r'^(?:cd\s+\S+|pushd\s+\S+|popd)\s*(?:&&|;)\s*(.+)', action, re.IGNORECASE | re.DOTALL)
        if m:
            inner = m.group(1).strip()
            result = cls._classify_bash(inner)
            if result != ActionType.UNKNOWN:
                return result

        for pattern in cls.MODIFICATION_PATTERNS:
            if re.search(pattern, action, re.IGNORECASE):
                return ActionType.MODIFICATION
        for pattern in cls.TEST_PATTERNS:
            if re.search(pattern, action, re.IGNORECASE):
                return ActionType.TEST
        for pattern in cls.NAVIGATION_PATTERNS:
            if re.search(pattern, action, re.IGNORECASE):
                return ActionType.NAVIGATION
        for pattern in cls.EXPLORATION_PATTERNS:
            if re.search(pattern, action, re.IGNORECASE):
                return ActionType.EXPLORATION
        for pattern in cls.UTILITY_PATTERNS:
            if re.search(pattern, action, re.IGNORECASE):
                return ActionType.UTILITY

        return ActionType.UNKNOWN


class BaseParser:
    """Base class for agent-specific parsers."""

    format_type: str = "unknown"
    classifier = ActionClassifier()

    def parse_file(self, file_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """
        Parse a single trajectory file.

        Returns:
            Tuple of (list of turns, info dict)
        """
        raise NotImplementedError

    def can_parse(self, file_path: Path, data: Any = None) -> bool:
        """
        Check if this parser can handle the given file.

        Args:
            file_path: Path to the trajectory file
            data: Pre-loaded JSON data (optional)

        Returns:
            True if this parser can handle the file
        """
        raise NotImplementedError

    def parse_directory(self, dir_path: Path) -> Tuple[List[Turn], Dict[str, Any]]:
        """
        Parse a directory-based trajectory (for agents that store data across multiple files).

        Args:
            dir_path: Path to the trajectory directory

        Returns:
            Tuple of (list of turns, info dict)
        """
        raise NotImplementedError

    def _extract_thought_action(self, content: str) -> Tuple[str, str]:
        """Extract thought and action from a message content string."""
        thought = ""
        action = ""

        # Look for THOUGHT section
        thought_match = re.search(
            r'(?:^|\n)(?:#+\s*)?THOUGHT\s*:?\s*(.*?)(?=(?:\n#+\s*ACTION\b)|```|<function|$)',
            content,
            re.DOTALL | re.IGNORECASE,
        )
        if thought_match:
            thought = thought_match.group(1).strip()

        # Try XML-style function calls first (OpenHands/Skywork format)
        # Format: <function=execute_bash><parameter=command>ls -la</parameter></function>
        func_match = re.search(r'<function=(\w+)>(.*?)</function>', content, re.DOTALL)
        if func_match:
            func_name = func_match.group(1)
            func_body = func_match.group(2)

            # Extract command parameter
            cmd_match = re.search(r'<parameter=command>(.*?)</parameter>', func_body, re.DOTALL)
            if cmd_match:
                action = cmd_match.group(1).strip()
            elif func_name == 'str_replace_editor':
                # For str_replace_editor, extract command and path
                cmd_match = re.search(r'<parameter=command>(\w+)</parameter>', func_body)
                path_match = re.search(r'<parameter=path>(.*?)</parameter>', func_body)
                if cmd_match:
                    cmd = cmd_match.group(1)
                    path = path_match.group(1) if path_match else ''
                    action = f"{cmd} {path}".strip()
            else:
                action = f"{func_name}: {func_body[:100]}"

            # If no explicit thought, use text before function call
            if not thought:
                pre_func = content.split('<function')[0].strip()
                if pre_func:
                    thought = pre_func[:500]

            return thought, action

        # Look for <bash_code>...</bash_code> tags (minimax-m2 format)
        bash_code_match = re.search(r'<bash_code>(.*?)</bash_code>', content, re.DOTALL)
        if bash_code_match:
            action = bash_code_match.group(1).strip()
            if not thought:
                pre = content[:bash_code_match.start()].strip()
                pre = re.sub(r'THOUGHT:\s*', '', pre, count=1, flags=re.IGNORECASE)
                if pre:
                    thought = pre[:500]
            return thought, action

        # Look for "Running command:" pattern (SAGE format)
        running_match = re.search(r'Running command:\s*(.*?)(?:\n\n|$)', content, re.DOTALL)
        if running_match:
            action = running_match.group(1).strip()
            # Extract thought from before "Running command:"
            if not thought:
                pre_running = content.split('Running command:')[0].strip()
                # Remove "THOUGHT: N/A" if present
                pre_running = re.sub(r'THOUGHT:\s*N/A\.?\s*', '', pre_running, flags=re.IGNORECASE)
                if pre_running:
                    thought = pre_running[:500]
            return thought, action

        # Look for bash code block
        action_match = re.search(r'```bash\s*(.*?)```', content, re.DOTALL)
        if action_match:
            action = action_match.group(1).strip()
        elif '```' in content:
            # Try generic code block
            action_match = re.search(r'```\s*(.*?)```', content, re.DOTALL)
            if action_match:
                action = action_match.group(1).strip()

        return thought, action

    def _normalize_content(self, content: Any) -> str:
        """Normalize content to a string."""
        if isinstance(content, list):
            parts = []
            for c in content:
                if isinstance(c, dict):
                    parts.append(c.get('text', str(c)))
                else:
                    parts.append(str(c))
            return ' '.join(parts)
        return str(content) if content else ""
