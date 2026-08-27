"""Curated workload for the increment 6 benchmark.

The paraphrases here are hand-written, not generated. Template-produced
variants ("What is X?" -> "What's X?") are trivially easy for an embedding
model, so a hit rate measured against them would say more about the template
than about the cache. These are real rewordings: different sentence structure,
different vocabulary, same intent.

The distinct prompts include a deliberate set of *near misses* — prompts that
are structurally almost identical to each other but semantically different
("capital of France" vs "capital of Peru"). Those are where a semantic cache
actually breaks, and a workload without them would flatter the results.
"""

import random
from dataclasses import dataclass
from typing import Literal

RequestKind = Literal["exact_repeat", "paraphrase", "novel"]


@dataclass(frozen=True)
class Cluster:
    """One question, asked several different ways. Every member of a cluster
    should legitimately be served the same cached answer."""

    id: str
    canonical: str
    paraphrases: tuple[str, ...]


@dataclass(frozen=True)
class Request:
    prompt: str
    cluster_id: str
    # What this request *should* be, given what the cache has already seen.
    # The benchmark compares this against what actually happened.
    kind: RequestKind


CLUSTERS: tuple[Cluster, ...] = (
    Cluster(
        "python-dedup",
        "How do I remove duplicates from a list in Python?",
        (
            "What's the best way to get unique values out of a Python list?",
            "In Python, how can I strip repeated elements from an array?",
            "Deduplicating a list in Python — what's the idiomatic approach?",
        ),
    ),
    Cluster(
        "git-undo-commit",
        "How do I undo the last commit in git?",
        (
            "I just committed something by mistake — how do I roll it back in git?",
            "What's the command to reverse my most recent git commit?",
            "Git: how can I take back a commit I just made?",
        ),
    ),
    Cluster(
        "docker-prune",
        "How do I delete unused Docker images?",
        (
            "My disk is full of old Docker images — how do I clean them up?",
            "What command removes dangling images in Docker?",
            "Docker is eating my storage. How do I get rid of unused images?",
        ),
    ),
    Cluster(
        "sql-joins",
        "What is the difference between an INNER JOIN and a LEFT JOIN?",
        (
            "In SQL, how does a left join differ from an inner join?",
            "Can you explain inner vs outer joins in a database query?",
            "When would I use LEFT JOIN instead of INNER JOIN?",
        ),
    ),
    Cluster(
        "http-status",
        "What does HTTP status code 502 mean?",
        (
            "I'm getting a 502 Bad Gateway error — what does that indicate?",
            "Explain the meaning of a 502 response from a web server.",
            "What causes an HTTP 502?",
        ),
    ),
    Cluster(
        "sourdough",
        "How do I start a sourdough starter from scratch?",
        (
            "What's the process for making a sourdough culture at home?",
            "I want to bake sourdough — how do I create the starter?",
            "Beginner's guide to cultivating wild yeast for bread?",
        ),
    ),
    Cluster(
        "cast-iron",
        "How should I season a cast iron skillet?",
        (
            "What's the right way to build up seasoning on cast iron cookware?",
            "My cast iron pan is sticky — how do I re-season it properly?",
            "Steps for seasoning a new cast iron pan?",
        ),
    ),
    Cluster(
        "espresso-grind",
        "Why is my espresso pulling too fast?",
        (
            "My shots are running through in 10 seconds — what's wrong?",
            "Espresso extraction is too quick and tastes sour. How do I fix it?",
            "What grind adjustment fixes an under-extracted espresso shot?",
        ),
    ),
    Cluster(
        "marathon-training",
        "How long should I train before running a marathon?",
        (
            "What's a realistic timeline to prepare for a full marathon?",
            "I've never run 26 miles — how many months of training do I need?",
            "Typical marathon training plan length for a beginner?",
        ),
    ),
    Cluster(
        "sleep-hygiene",
        "What can I do to fall asleep faster at night?",
        (
            "I lie awake for hours — any tips for getting to sleep quicker?",
            "How do I improve my sleep onset time naturally?",
            "Struggling with insomnia. What actually helps you drift off?",
        ),
    ),
    Cluster(
        "vitamin-d",
        "How much vitamin D should an adult take daily?",
        (
            "What's the recommended daily dose of vitamin D for grown-ups?",
            "Is there a standard vitamin D supplement amount for adults?",
            "Daily vitamin D intake guidance?",
        ),
    ),
    Cluster(
        "tokyo-transit",
        "What's the best way to get around Tokyo as a tourist?",
        (
            "How should a visitor navigate public transport in Tokyo?",
            "Is the metro or JR better for sightseeing in Tokyo?",
            "Getting around Tokyo without a car — what do you recommend?",
        ),
    ),
    Cluster(
        "schengen-visa",
        "How long can I stay in the Schengen area on a tourist visa?",
        (
            "What's the maximum duration of a Schengen tourist stay?",
            "Explain the 90/180 rule for visiting Europe.",
            "How many days am I allowed in Schengen countries as a visitor?",
        ),
    ),
    Cluster(
        "jet-lag",
        "What's the fastest way to recover from jet lag?",
        (
            "How do I adjust to a new time zone quickly after a long flight?",
            "Any proven strategies for beating jet lag?",
            "Tips to reset my body clock after international travel?",
        ),
    ),
    Cluster(
        "index-funds",
        "Are index funds a good investment for beginners?",
        (
            "Should someone new to investing start with index funds?",
            "Is putting money into a low-cost index tracker sensible for a novice?",
            "Why do people recommend index funds to first-time investors?",
        ),
    ),
    Cluster(
        "mortgage-vs-rent",
        "Is it better to rent or buy a house?",
        (
            "Should I keep renting or take out a mortgage?",
            "What are the tradeoffs between buying property and renting long term?",
            "Renting versus homeownership — which makes more financial sense?",
        ),
    ),
    Cluster(
        "credit-score",
        "How can I improve my credit score?",
        (
            "What actually raises your credit rating over time?",
            "My credit score is low — what steps will bring it up?",
            "Ways to build better credit history?",
        ),
    ),
    Cluster(
        "photosynthesis",
        "How does photosynthesis work?",
        (
            "Explain the process plants use to convert sunlight into energy.",
            "What happens chemically when a plant photosynthesises?",
            "Can you walk me through how leaves turn light into sugar?",
        ),
    ),
    Cluster(
        "black-holes",
        "What happens if you fall into a black hole?",
        (
            "Describe what an observer would experience crossing an event horizon.",
            "If someone dropped into a black hole, what would happen to them?",
            "What does spaghettification mean for something entering a black hole?",
        ),
    ),
    Cluster(
        "crispr",
        "What is CRISPR and how does it edit genes?",
        (
            "Explain the mechanism behind CRISPR gene editing.",
            "How do scientists use CRISPR-Cas9 to modify DNA?",
            "What makes CRISPR different from older genetic engineering methods?",
        ),
    ),
    Cluster(
        "rome-fall",
        "Why did the Roman Empire collapse?",
        (
            "What were the main causes of Rome's decline?",
            "Explain the factors that brought down the Western Roman Empire.",
            "How did the Roman Empire actually end?",
        ),
    ),
    Cluster(
        "printing-press",
        "How did the printing press change Europe?",
        (
            "What impact did Gutenberg's invention have on European society?",
            "Why was movable type such a turning point in history?",
            "Describe the social effects of printing in early modern Europe.",
        ),
    ),
    Cluster(
        "cuban-missile-crisis",
        "What caused the Cuban Missile Crisis?",
        (
            "Why did the US and USSR nearly go to war over Cuba in 1962?",
            "Explain the origins of the 1962 standoff over missiles in Cuba.",
            "What led to the confrontation between Kennedy and Khrushchev?",
        ),
    ),
    Cluster(
        "regex-email",
        "How do I validate an email address with a regular expression?",
        (
            "What regex pattern should I use to check email format?",
            "Is there a reliable regular expression for email validation?",
            "How can I verify an email looks well-formed using regex?",
        ),
    ),
    Cluster(
        "rest-vs-graphql",
        "What are the tradeoffs between REST and GraphQL?",
        (
            "When should I pick GraphQL over a REST API?",
            "Compare REST and GraphQL for building a backend.",
            "Advantages and downsides of GraphQL versus RESTful endpoints?",
        ),
    ),
)

# One-off queries that belong to no cluster. Each is its own singleton for
# labelling purposes, so if one of them semantically matches a cached entry
# that's a false positive by construction.
#
# The pairs below are deliberately adversarial: near-identical wording, and a
# completely different correct answer. This is the failure mode that actually
# matters for a semantic cache, and it's exactly what a threshold sweep needs
# to be measured against.
DISTINCT_PROMPTS: tuple[str, ...] = (
    # --- adversarial near-misses (structurally alike, semantically different)
    "What is the capital of France?",
    "What is the capital of Peru?",
    "Convert 100 US dollars to euros.",
    "Convert 5000 Japanese yen to British pounds.",
    "How do I reverse a string in Python?",
    "How do I reverse a linked list in Python?",
    "Who wrote Hamlet?",
    "Who wrote Macbeth?",
    "What is the boiling point of water?",
    "What is the melting point of iron?",
    "How tall is Mount Everest?",
    "How deep is the Mariana Trench?",
    "What year did World War I begin?",
    "What year did World War II end?",
    "How do I center a div horizontally in CSS?",
    "How do I center a div vertically in CSS?",
    # --- genuinely unrelated one-offs
    "What's a good gift for a five-year-old's birthday?",
    "Explain the offside rule in football.",
    "How do I change a flat bicycle tyre?",
    "What is the difference between weather and climate?",
    "Recommend a documentary about deep sea life.",
    "How does noise-cancelling in headphones work?",
    "What should I look for when adopting a rescue dog?",
    "Why do onions make you cry when chopped?",
    "How do submarines control their depth?",
    "What is the origin of the phrase 'break a leg'?",
    "How long does it take light from the Sun to reach Earth?",
    "What's the difference between a virus and a bacterium?",
    "How do I remove a red wine stain from a carpet?",
    "Explain how a heat pump works in winter.",
    "What are the rules of chess castling?",
    "Why is the sky blue during the day?",
    "How do I tune a guitar by ear?",
    "What causes the northern lights?",
    "How is maple syrup made?",
    "What's the safest way to store passwords?",
    "How do bees decide where to build a hive?",
    "What is the Fermi paradox?",
)


def build_trace(
    n_requests: int,
    seed: int,
    distinct_ratio: float = 0.30,
    exact_ratio: float = 0.55,
    zipf_alpha: float = 1.0,
) -> list[Request]:
    """Generate a request trace with a realistically skewed access pattern.

    Cluster popularity follows a Zipf-like curve (weight 1/rank**alpha) rather
    than being uniform, because real cache traffic is heavily skewed toward a
    few hot topics. Sampling uniformly would understate the hit rate a cache
    achieves in practice.

    ``distinct_ratio`` is how often a one-off prompt is issued instead of a
    cluster member; ``exact_ratio`` is how often a cluster is queried with its
    canonical wording (an exact repeat once seen) rather than a paraphrase.

    Each request is labelled with what it *should* be given what the trace has
    already issued — first sighting of anything is ``novel`` and must miss.
    """
    rng = random.Random(seed)

    cluster_weights = [1.0 / (rank**zipf_alpha) for rank in range(1, len(CLUSTERS) + 1)]
    distinct_weights = [
        1.0 / (rank**zipf_alpha) for rank in range(1, len(DISTINCT_PROMPTS) + 1)
    ]

    seen_prompts: set[str] = set()
    seen_clusters: set[str] = set()
    trace: list[Request] = []

    for _ in range(n_requests):
        if rng.random() < distinct_ratio:
            prompt = rng.choices(DISTINCT_PROMPTS, weights=distinct_weights)[0]
            cluster_id = f"distinct::{DISTINCT_PROMPTS.index(prompt)}"
        else:
            cluster = rng.choices(CLUSTERS, weights=cluster_weights)[0]
            cluster_id = cluster.id
            if rng.random() < exact_ratio:
                prompt = cluster.canonical
            else:
                prompt = rng.choice(cluster.paraphrases)

        if prompt in seen_prompts:
            kind: RequestKind = "exact_repeat"
        elif cluster_id in seen_clusters:
            kind = "paraphrase"
        else:
            kind = "novel"

        seen_prompts.add(prompt)
        seen_clusters.add(cluster_id)
        trace.append(Request(prompt=prompt, cluster_id=cluster_id, kind=kind))

    return trace
