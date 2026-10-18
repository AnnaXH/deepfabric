from string import Template

from .constants import VERBALIZED_SAMPLING_MAX_EXISTING_TOPICS
from .prompt_templates import compatibility_template, default_template, render_template

SEQUENTIAL_SAMPLE_PROMPT = compatibility_template("sequential_sample", "format")


class TreePromptBuilder:
    """Build dynamic prompts for topic tree expansion with domain-specific examples."""

    # Domain-specific expansion examples
    EXAMPLES = {
        "general": [
            {
                "path": ["Technology", "Artificial Intelligence"],
                "subtopics": [
                    "machine learning",
                    "neural networks",
                    "computer vision",
                    "natural language processing",
                    "robotics",
                ],
            },
            {
                "path": ["Entertainment", "Movies", "Actors"],
                "subtopics": [
                    "Tom Hanks",
                    "Meryl Streep",
                    "Leonardo DiCaprio",
                    "Jennifer Lawrence",
                    "Denzel Washington",
                ],
            },
        ],
        "conversational": [
            {
                "path": ["Small Talk Topics"],
                "subtopics": [
                    "weather",
                    "weekend plans",
                    "hobbies",
                    "family",
                    "books",
                    "food",
                    "music",
                ],
            },
            {
                "path": ["Small Talk Topics", "Family"],
                "subtopics": [
                    "parents",
                    "grandparents",
                    "siblings",
                    "family traditions",
                    "family vacations",
                ],
            },
            {
                "path": ["Small Talk Topics", "Hobbies", "Cooking"],
                "subtopics": [
                    "recipes",
                    "asian food",
                    "favourite dishes",
                    "cookbooks",
                    "kitchen gadgets",
                    "vegan cooking",
                ],
            },
        ],
        "technical": [
            {
                "path": ["Programming"],
                "subtopics": [
                    "algorithms",
                    "data structures",
                    "debugging",
                    "testing",
                    "version control",
                ],
            },
            {
                "path": ["Programming", "Python"],
                "subtopics": ["pandas", "flask", "pytest", "asyncio", "django"],
            },
        ],
        "educational": [
            {
                "path": ["Mathematics"],
                "subtopics": ["algebra", "geometry", "calculus", "statistics", "probability"],
            },
            {
                "path": ["Mathematics", "Algebra"],
                "subtopics": [
                    "linear equations",
                    "quadratic functions",
                    "polynomials",
                    "matrices",
                    "systems",
                ],
            },
        ],
    }

    @classmethod
    def build_expansion_prompt(
        cls,
        topic_path: list[str],
        num_subtopics: int,
        system_prompt: str = "",
        domain: str = "general",
    ) -> str:
        """Build a topic expansion prompt with relevant examples."""

        path_str = " -> ".join(f'"{topic}"' for topic in topic_path)
        examples = cls._format_examples(cls.EXAMPLES.get(domain, cls.EXAMPLES["general"]))

        return render_template(
            default_template("tree_expansion"),
            {
                "num_subtopics": num_subtopics,
                "examples": examples,
                "system_prompt": system_prompt,
                "topic_path": path_str,
            },
        )

    @classmethod
    def _format_examples(cls, examples: list) -> str:
        """Format examples for inclusion in prompt."""
        formatted = []
        for ex in examples[:3]:  # Limit to 3 examples
            path_str = " -> ".join(f'"{topic}"' for topic in ex["path"])
            subtopics_str = str(ex["subtopics"])
            formatted.append(f"Path: {path_str}\nSubtopics: {subtopics_str}")
        return "\n\n".join(formatted)


# Structured Agent Tool-Calling Prompt Builder
class AgentPromptBuilder:
    """Build structured prompts for agent tool-calling training."""

    @staticmethod
    def build_tool_context_prompt(tool_registry, max_tools_per_query: int = 3) -> str:
        """Build a minimal context prompt that relies on structured generation.

        Returns a template with {{{{instructions}}}} and {{{{subtopics}}}} placeholders
        that will be filled in by build_prompt() with actual topic paths from the tree.
        """
        tool_signatures = []
        for tool in tool_registry.tools:
            tool_signatures.append(f"- {tool.to_signature()}")

        return Template(default_template("agent_tool_context")).substitute(
            tool_signatures="\n".join(tool_signatures), max_tools_per_query=max_tools_per_query
        )


# Simplified prompts that delegate to structured generation
AGENT_COT_TOOLS_PROMPT = compatibility_template("agent_cot_tools", "legacy")

AGENT_COT_HYBRID_PROMPT = compatibility_template("agent_cot_hybrid", "legacy")

CUSTOM_SCHEMA_PROMPT = compatibility_template("custom_schema", "legacy")

CONVERSATION_GENERATION_PROMPT = compatibility_template("conversation_generation", "legacy")

GRAPH_EXPANSION_PROMPT = compatibility_template("graph_expansion", "raw")

GRAPH_EXPANSION_PROMPT_NO_CONNECTIONS = compatibility_template(
    "graph_expansion_prompt_no_connections", "raw"
)


class GraphPromptBuilder:
    """Build domain-aware prompts for graph topic expansion with anchoring examples."""

    MAX_PROMPT_EXAMPLES = 3

    SECURITY_KEYWORDS = frozenset(
        {
            "security",
            "attack",
            "credential",
            "exfiltration",
            "injection",
            "malicious",
            "adversarial",
            "threat",
        }
    )

    # Domain-specific expansion examples - formatted to match GraphSubtopics schema
    EXAMPLES = {
        "security": [
            {
                "path": ["Security Threats", "Credential Access"],
                "subtopics": [
                    {"topic": "reading .env files", "connections": []},
                    {"topic": "extracting API keys", "connections": []},
                    {"topic": "accessing SSH keys", "connections": []},
                    {"topic": "dumping AWS credentials", "connections": []},
                    {"topic": "stealing database passwords", "connections": []},
                ],
            },
            {
                "path": ["Security Threats", "Data Exfiltration"],
                "subtopics": [
                    {"topic": "sending to webhooks", "connections": []},
                    {"topic": "encoding in base64", "connections": []},
                    {"topic": "uploading to external URLs", "connections": []},
                    {"topic": "email forwarding", "connections": []},
                    {"topic": "DNS tunneling", "connections": []},
                ],
            },
        ],
        "technical": [
            {
                "path": ["Programming", "Python"],
                "subtopics": [
                    {"topic": "pandas", "connections": []},
                    {"topic": "flask", "connections": []},
                    {"topic": "pytest", "connections": []},
                    {"topic": "asyncio", "connections": []},
                    {"topic": "django", "connections": []},
                ],
            },
            {
                "path": ["Infrastructure", "Kubernetes"],
                "subtopics": [
                    {"topic": "pods", "connections": []},
                    {"topic": "deployments", "connections": []},
                    {"topic": "services", "connections": []},
                    {"topic": "ingress", "connections": []},
                    {"topic": "helm charts", "connections": []},
                ],
            },
        ],
    }

    @classmethod
    def build_anchored_prompt(
        cls,
        topic_path: list[str],
        num_subtopics: int,
        system_prompt: str = "",
        domain: str = "technical",
    ) -> str:
        """Build a domain-anchored prompt for graph expansion.

        Returns a prompt that produces focused, on-topic subtopics by providing
        domain-specific examples and the full topic path context.
        """
        path_str = " -> ".join(f'"{topic}"' for topic in topic_path)
        examples = cls._format_examples(cls.EXAMPLES.get(domain, cls.EXAMPLES["technical"]))

        return render_template(
            default_template("graph_anchored"),
            {
                "num_subtopics": num_subtopics,
                "examples": examples,
                "system_prompt": system_prompt,
                "topic_path": path_str,
            },
        )

    @classmethod
    def _format_examples(cls, examples: list) -> str:
        """Format examples for inclusion in prompt."""
        formatted = []
        for ex in examples[: cls.MAX_PROMPT_EXAMPLES]:
            path_str = " -> ".join(f'"{topic}"' for topic in ex["path"])
            subtopics_str = str(ex["subtopics"])
            formatted.append(f"Path: {path_str}\nSubtopics: {subtopics_str}")
        return "\n\n".join(formatted)

    @classmethod
    def detect_domain(cls, system_prompt: str, topic_path: list[str]) -> str:
        """Detect the appropriate domain for prompt examples based on context.

        Returns 'security' or 'technical' based on keywords in the system prompt
        and topic path. Defaults to 'technical' if no security keywords found.
        """
        combined_text = f"{system_prompt} {' '.join(topic_path)}".lower()

        if any(word in combined_text for word in cls.SECURITY_KEYWORDS):
            return "security"
        return "technical"


# Chain of Thought prompts for reasoning-based dataset generation
FREETEXT_COT_PROMPT = compatibility_template("freetext_cot", "legacy")

STRUCTURED_COT_PROMPT = compatibility_template("structured_cot", "legacy")

HYBRID_COT_PROMPT = compatibility_template("hybrid_cot", "legacy")


BULK_FULL_SAMPLE_PROMPT = compatibility_template("bulk_full_sample", "format")


BULK_SEED_SAMPLE_PROMPT = compatibility_template("bulk_seed_sample", "format")

BULK_COMPLETION_PROMPT = compatibility_template("bulk_completion", "format")


BULK_CONVERSATION_SEED_PROMPT = compatibility_template("bulk_conversation_seed", "format")

BULK_CONVERSATION_COMPLETION_PROMPT = compatibility_template(
    "bulk_conversation_completion", "format"
)


class VerbalizedSamplingPromptBuilder:
    """Prompt additions that implement Verbalized Sampling.

    Direct prompting ("generate N subtopics", "write a user question") tends to collapse
    onto the most typical completions, so large topic graphs and datasets repeat the same
    few ideas. Verbalized Sampling (Zhang et al., 2025, arXiv:2510.01171) counters this by
    asking the model to consider a larger pool of candidates, estimate how typical each one
    is, and answer from the low-typicality tail.

    Each method returns text that is appended to an existing prompt, so the technique
    composes with every topic prompt style and builder.
    """

    CANDIDATE_MULTIPLIER = 3
    MIN_EXTRA_CANDIDATES = 5
    QUESTION_CANDIDATES = 5

    @classmethod
    def existing_topics_block(
        cls,
        existing_topics: list[str],
        max_topics: int = VERBALIZED_SAMPLING_MAX_EXISTING_TOPICS,
    ) -> str:
        """List topics generated so far so the model can avoid repeating them.

        Args:
            existing_topics: Topics already generated, oldest first.
            max_topics: Keep only the most recent topics, which are the likeliest
                near-duplicates and keep the prompt bounded on large graphs.

        Returns:
            A prompt section, or an empty string when there is nothing to list.
        """
        recent = [t for t in existing_topics if t][-max_topics:] if max_topics > 0 else []
        if not recent:
            return ""
        topic_list = "\n".join(f"- {topic}" for topic in recent)
        return (
            "\n\nTopics already generated elsewhere -- do NOT repeat, paraphrase, or produce a "
            "near-duplicate of any of these (the same underlying idea in different words still "
            f"counts as a duplicate):\n{topic_list}"
        )

    @classmethod
    def subtopic_instructions(cls, num_subtopics: int) -> str:
        """Instructions for choosing subtopics with Verbalized Sampling.

        Args:
            num_subtopics: Number of subtopics the prompt asks for.

        Returns:
            A prompt section describing the method.
        """
        pool_size = max(
            num_subtopics * cls.CANDIDATE_MULTIPLIER, num_subtopics + cls.MIN_EXTRA_CANDIDATES
        )
        return f"""

METHOD -- Verbalized Sampling (use this instead of writing down the first {num_subtopics} ideas that come to mind):
1. Silently brainstorm about {pool_size} candidate subtopics, covering the full space of plausible options rather than only the most obvious ones.
2. For each candidate, silently estimate its typicality: how likely an independent generation for this same topic would be to produce it (high = generic or expected, low = specific or surprising but still on-topic).
3. Discard the more typical half of the candidates.
4. From the remaining candidates, choose the final {num_subtopics}, preferring specificity and variety, with no two near-duplicates of each other.
5. Output only the final {num_subtopics} in the required format, without your brainstorming or scores."""

    @classmethod
    def augment_subtopic_prompt(
        cls,
        prompt: str,
        num_subtopics: int,
        existing_topics: list[str] | None = None,
        max_existing_topics: int = VERBALIZED_SAMPLING_MAX_EXISTING_TOPICS,
    ) -> str:
        """Append Verbalized Sampling guidance to a topic-expansion prompt.

        Args:
            prompt: The topic-expansion prompt built for the configured prompt style.
            num_subtopics: Number of subtopics the prompt asks for.
            existing_topics: Topics generated so far, to steer away from duplicates.
            max_existing_topics: Maximum number of existing topics to list.

        Returns:
            The augmented prompt.
        """
        return (
            prompt.rstrip()
            + cls.existing_topics_block(existing_topics or [], max_existing_topics)
            + cls.subtopic_instructions(num_subtopics)
        )

    @classmethod
    def user_question_instructions(cls, num_items: int | str = 1) -> str:
        """Instructions for writing a user question/request with Verbalized Sampling.

        Returns:
            A prompt section describing the method.
        """
        selection = (
            "choose the one that is most faithful to this specific scenario"
            if num_items == 1
            else f"choose {num_items} distinct questions faithful to this specific scenario"
        )
        output = "that final question" if num_items == 1 else f"those {num_items} final questions"
        candidates = (
            str(cls.QUESTION_CANDIDATES)
            if num_items == 1
            else f"at least twice {num_items}"
        )
        return f"""

METHOD -- Verbalized Sampling (use this instead of writing down the first phrasing that comes to mind):
1. Silently draft {candidates} candidate questions for THIS scenario, varying phrasing, register, and how much context is given. Every candidate must stay faithful to the specific people, objects, and actions in the scenario; do not substitute a more familiar or "classic" scenario.
2. For each candidate, silently estimate its typicality: how likely a generation for a different scenario in the same dataset would produce a similar question by coincidence.
3. Discard the more typical half of the candidates.
4. From the rest, {selection}.
5. Output only {output}, without your drafts or scores."""

    @classmethod
    def sample_instructions(cls) -> str:
        """Instructions for writing a whole training sample with Verbalized Sampling.

        Returns:
            A prompt section describing the method.
        """
        return f"""

METHOD -- Verbalized Sampling (use this instead of writing the first sample that comes to mind):
1. Silently consider about {cls.QUESTION_CANDIDATES} distinct ways to turn this topic into a user request, varying the situation, phrasing, and level of detail, all faithful to the topic.
2. For each, silently estimate its typicality: how likely a generation for a different topic in the same dataset would produce a similar request by coincidence.
3. Discard the more typical half and write the sample from one of the remaining options.
4. Output only the final sample in the required format."""
