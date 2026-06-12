"""
Curated skills taxonomy with alias normalization.

Replaces the previous ~70-entry hardcoded keyword set. Each entry maps a CANONICAL
skill name to the surface forms that should resolve to it (all lowercase). The parser
matches surface forms (exact, via spaCy PhraseMatcher) and reports the canonical name,
so "reactjs", "react.js" and "react" all collapse to "react".

Design rules:
  * Surface forms are lowercase; matching is case-insensitive.
  * Ambiguous bare tokens that are also common English words (e.g. "go", "r", "c",
    "d") are intentionally represented only by unambiguous forms ("golang",
    "r programming", "objective-c") to avoid false positives. Semantic augmentation
    in the parser recovers the rest.
"""

# canonical -> list of surface forms (lowercase). The canonical itself need not be a surface form.
SKILL_ALIASES: dict[str, list[str]] = {
    # ── Languages ──
    "python": ["python"],
    "java": ["java"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", "c sharp", ".net c#"],
    "go": ["golang", "go lang"],
    "rust": ["rust", "rustlang"],
    "ruby": ["ruby"],
    "php": ["php"],
    "kotlin": ["kotlin"],
    "swift": ["swift"],
    "scala": ["scala"],
    "r": ["r programming", "rlang", "r language"],
    "matlab": ["matlab"],
    "perl": ["perl"],
    "objective-c": ["objective-c", "objective c"],
    "dart": ["dart"],
    "elixir": ["elixir"],
    "haskell": ["haskell"],
    "lua": ["lua"],
    "solidity": ["solidity"],
    "sql": ["sql"],
    "bash": ["bash", "shell scripting", "shell script"],
    "powershell": ["powershell"],

    # ── Frontend ──
    "react": ["react", "reactjs", "react.js"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vuejs", "vue.js"],
    "svelte": ["svelte", "sveltekit"],
    "nextjs": ["nextjs", "next.js"],
    "nuxt": ["nuxt", "nuxt.js"],
    "redux": ["redux"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "sass": ["sass", "scss"],
    "tailwind": ["tailwind", "tailwindcss", "tailwind css"],
    "bootstrap": ["bootstrap"],
    "jquery": ["jquery"],
    "webpack": ["webpack"],
    "vite": ["vite"],

    # ── Backend / frameworks ──
    "node": ["node", "nodejs", "node.js"],
    "express": ["express", "expressjs", "express.js"],
    "nestjs": ["nestjs", "nest.js"],
    "fastapi": ["fastapi"],
    "django": ["django"],
    "flask": ["flask"],
    "spring": ["spring", "spring boot", "springboot"],
    "laravel": ["laravel"],
    "rails": ["rails", "ruby on rails"],
    "dotnet": [".net", "dotnet", "asp.net", "asp net"],
    "graphql": ["graphql"],
    "grpc": ["grpc"],
    "rest": ["rest", "restful", "rest api"],
    "microservices": ["microservices", "microservice"],

    # ── Databases ──
    "postgresql": ["postgresql", "postgres", "psql"],
    "mysql": ["mysql"],
    "sqlite": ["sqlite"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "cassandra": ["cassandra"],
    "elasticsearch": ["elasticsearch", "elastic search"],
    "dynamodb": ["dynamodb"],
    "oracle": ["oracle db", "oracle database"],
    "mssql": ["sql server", "ms sql", "mssql"],
    "neo4j": ["neo4j"],
    "snowflake": ["snowflake"],
    "bigquery": ["bigquery", "big query"],

    # ── Cloud / DevOps ──
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform"],
    "ansible": ["ansible"],
    "jenkins": ["jenkins"],
    "github actions": ["github actions"],
    "gitlab ci": ["gitlab ci", "gitlab-ci"],
    "circleci": ["circleci", "circle ci"],
    "ci/cd": ["ci/cd", "cicd", "ci cd"],
    "prometheus": ["prometheus"],
    "grafana": ["grafana"],
    "nginx": ["nginx"],
    "kafka": ["kafka", "apache kafka"],
    "rabbitmq": ["rabbitmq"],
    "celery": ["celery"],
    "linux": ["linux", "unix"],
    "git": ["git"],

    # ── Data / ML / AI ──
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning"],
    "nlp": ["nlp", "natural language processing"],
    "computer vision": ["computer vision", "opencv"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "tf"],
    "keras": ["keras"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "spark": ["spark", "apache spark", "pyspark"],
    "hadoop": ["hadoop"],
    "airflow": ["airflow", "apache airflow"],
    "tableau": ["tableau"],
    "power bi": ["power bi", "powerbi"],
    "hugging face": ["hugging face", "huggingface", "transformers"],
    "langchain": ["langchain"],
    "llm": ["llm", "large language model", "large language models"],

    # ── Mobile ──
    "android": ["android"],
    "ios": ["ios"],
    "flutter": ["flutter"],
    "react native": ["react native"],

    # ── Tooling / methodology ──
    "agile": ["agile", "scrum", "kanban"],
    "jira": ["jira"],
    "figma": ["figma"],
    "postman": ["postman"],
    "selenium": ["selenium"],
    "playwright": ["playwright"],
    "cypress": ["cypress"],
}

# All canonical skill names — used as the vocabulary for semantic matching.
CANONICAL_SKILLS: list[str] = sorted(SKILL_ALIASES.keys())

# surface form (lowercase) -> canonical name
SURFACE_TO_CANONICAL: dict[str, str] = {
    surface: canonical
    for canonical, surfaces in SKILL_ALIASES.items()
    for surface in surfaces
}


def normalize_skill(raw: str) -> str:
    """Map an arbitrary skill string to its canonical form, or lowercase-trim it."""
    key = raw.strip().lower()
    return SURFACE_TO_CANONICAL.get(key, key)
