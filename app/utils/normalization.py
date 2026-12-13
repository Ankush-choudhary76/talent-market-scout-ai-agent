"""Normalization utilities for locations, skills, and job posting deduplication."""

from __future__ import annotations

import hashlib
import re
from app.schemas.market_brief import JobPosting

# Country inference map for Adzuna API
LOCATION_COUNTRY_MAP: dict[str, str] = {
    "india": "in",
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "gurgaon": "in",
    "noida": "in",
    "uk": "gb",
    "united kingdom": "gb",
    "london": "gb",
    "manchester": "gb",
    "birmingham": "gb",
    "edinburgh": "gb",
    "usa": "us",
    "united states": "us",
    "new york": "us",
    "california": "us",
    "texas": "us",
    "san francisco": "us",
    "austin": "us",
    "seattle": "us",
    "chicago": "us",
    "boston": "us",
    "canada": "ca",
    "toronto": "ca",
    "vancouver": "ca",
    "australia": "au",
    "sydney": "au",
    "melbourne": "au",
    "germany": "de",
    "berlin": "de",
    "munich": "de",
    "singapore": "sg",
}

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "in": "INR",
    "gb": "GBP",
    "us": "USD",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "sg": "SGD",
}

# Canonical skill mapping (lowercase alias -> canonical display name)
SKILL_SYNONYMS: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "t-sql": "SQL",
    "tsql": "SQL",
    "sql": "SQL",
    "python": "Python",
    "py": "Python",
    "r": "R",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "excel": "Excel",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "google sheets": "Google Sheets",
    "looker": "Looker",
    "looker studio": "Looker Studio",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "docker": "Docker",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "git": "Git",
    "github": "Git",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "apache spark": "Apache Spark",
    "airflow": "Apache Airflow",
    "apache airflow": "Apache Airflow",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery",
    "redshift": "Amazon Redshift",
    "etl": "ETL",
    "elt": "ETL",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "llm": "LLMs",
    "llms": "LLMs",
    "generative ai": "Generative AI",
    "genai": "Generative AI",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "statistics": "Statistics",
    "statistical analysis": "Statistics",
    "a/b testing": "A/B Testing",
    "ab testing": "A/B Testing",
    "data visualization": "Data Visualization",
    "data modeling": "Data Modeling",
    "data warehousing": "Data Warehousing",
    "java": "Java",
    "c++": "C++",
    "go": "Go",
    "golang": "Go",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "rest api": "REST APIs",
    "rest apis": "REST APIs",
    "graphql": "GraphQL",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "kafka": "Apache Kafka",
    "terraform": "Terraform",
    "linux": "Linux",
    # Soft skills
    "communication": "Communication",
    "stakeholder management": "Stakeholder Management",
    "problem solving": "Problem Solving",
    "problem-solving": "Problem Solving",
    "analytical thinking": "Analytical Thinking",
    "collaboration": "Collaboration",
    "teamwork": "Collaboration",
    "presentation": "Presentation Skills",
    "storytelling": "Data Storytelling",
    "data storytelling": "Data Storytelling",
    "leadership": "Leadership",
    "agile": "Agile",
    "scrum": "Agile",
}


def infer_country_code(location: str, default: str = "in") -> str:
    """Infer Adzuna 2-letter country code from a location string."""
    loc_lower = location.lower().strip()
    for key, code in LOCATION_COUNTRY_MAP.items():
        if re.search(rf"\b{re.escape(key)}\b", loc_lower):
            return code
    return default


def infer_currency_for_country(country_code: str) -> str:
    """Return default reporting currency for a country code."""
    return COUNTRY_CURRENCY_MAP.get(country_code.lower(), "USD")


def normalize_skill_name(skill: str) -> str:
    """Normalize a skill name to its canonical form."""
    cleaned = re.sub(r"\s+", " ", skill.strip())
    lowered = cleaned.lower()
    if lowered in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[lowered]
    return cleaned


def deduplicate_postings(postings: list[JobPosting]) -> list[JobPosting]:
    """Remove duplicate job postings by posting_id, URL, or normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_fingerprints: set[str] = set()
    unique: list[JobPosting] = []

    for p in postings:
        if p.posting_id in seen_ids:
            continue
        if p.url:
            norm_url = p.url.split("?")[0].rstrip("/").lower()
            if norm_url in seen_urls:
                continue
            seen_urls.add(norm_url)

        fp_raw = f"{p.title.lower().strip()}|{p.company.lower().strip()}|{p.location.lower().strip()}"
        fp = hashlib.md5(fp_raw.encode("utf-8")).hexdigest()
        if fp in seen_fingerprints:
            continue

        seen_ids.add(p.posting_id)
        seen_fingerprints.add(fp)
        unique.append(p)

    return unique
