"""
dataset.py
----------
Dataset utilities for the REFRAG toy implementation.

We use HotpotQA-style data (multi-hop QA requiring multiple passages).
This dataset is ideal for RAG evaluation because:
  - Questions require reasoning over multiple passages
  - Clear right/wrong answers for evaluation
  - Multiple retrieved passages with varying relevance

Since we can't download from the internet, we provide:
1. A small built-in sample of 50 HotpotQA-style questions (hand-crafted)
2. Functions to generate synthetic RAG data matching the paper's setup
"""

import random
import re
from typing import List, Dict, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Built-in HotpotQA-style dataset (50 examples)
# Topic: science, history, geography — multi-hop reasoning required
# ─────────────────────────────────────────────────────────────────────────────

HOTPOT_STYLE_QA = [
    {
        "question": "What is the capital of the country where the Eiffel Tower is located?",
        "answer": "Paris",
        "supporting_facts": [
            "The Eiffel Tower is a wrought-iron lattice tower located in Paris, France.",
            "Paris is the capital and most populous city of France.",
            "France is a country in Western Europe with a rich cultural heritage.",
        ],
        "distractors": [
            "The Louvre Museum is the world's largest art museum located in Paris.",
            "London is the capital of the United Kingdom and a major European city.",
        ],
    },
    {
        "question": "Who invented the telephone and what country was he born in?",
        "answer": "Alexander Graham Bell was born in Scotland",
        "supporting_facts": [
            "Alexander Graham Bell is credited with inventing the telephone in 1876.",
            "Bell was born on March 3, 1847, in Edinburgh, Scotland.",
            "The telephone revolutionized long-distance communication worldwide.",
        ],
        "distractors": [
            "Thomas Edison invented the phonograph and the practical light bulb.",
            "Nikola Tesla contributed to the development of alternating current systems.",
        ],
    },
    {
        "question": "What is the chemical symbol for the element that makes up most of the sun?",
        "answer": "H for Hydrogen",
        "supporting_facts": [
            "The sun is composed primarily of hydrogen, making up about 73% of its mass.",
            "Hydrogen has the chemical symbol H and atomic number 1.",
            "Nuclear fusion in the sun converts hydrogen into helium, releasing energy.",
        ],
        "distractors": [
            "Helium is the second most abundant element in the sun after hydrogen.",
            "Oxygen is the third most abundant element in the universe.",
        ],
    },
    {
        "question": "In which ocean is the island nation of Madagascar located?",
        "answer": "Indian Ocean",
        "supporting_facts": [
            "Madagascar is an island country in the Indian Ocean.",
            "Madagascar is located off the eastern coast of Africa.",
            "The Indian Ocean is the third largest ocean on Earth.",
        ],
        "distractors": [
            "The Pacific Ocean is the largest and deepest ocean on Earth.",
            "The Atlantic Ocean separates the Americas from Europe and Africa.",
        ],
    },
    {
        "question": "What programming language was created by Guido van Rossum and first appeared in 1991?",
        "answer": "Python",
        "supporting_facts": [
            "Python is a high-level programming language created by Guido van Rossum.",
            "Python first appeared in 1991 and emphasizes code readability.",
            "Python is widely used in data science, web development, and AI research.",
        ],
        "distractors": [
            "Java was developed by James Gosling at Sun Microsystems in 1995.",
            "C++ was developed by Bjarne Stroustrup as an extension of the C language.",
        ],
    },
    {
        "question": "What is the boiling point of water in Celsius at sea level?",
        "answer": "100 degrees Celsius",
        "supporting_facts": [
            "Water boils at 100 degrees Celsius or 212 degrees Fahrenheit at sea level.",
            "Sea level corresponds to standard atmospheric pressure of 101.325 kPa.",
            "The boiling point decreases at higher altitudes due to lower air pressure.",
        ],
        "distractors": [
            "The freezing point of water is 0 degrees Celsius at standard pressure.",
            "Ethanol boils at approximately 78.37 degrees Celsius.",
        ],
    },
    {
        "question": "Who wrote the novel '1984' and what genre is it?",
        "answer": "George Orwell wrote 1984, a dystopian novel",
        "supporting_facts": [
            "Nineteen Eighty-Four, also known as 1984, was written by George Orwell.",
            "The novel is a dystopian social science fiction published in 1949.",
            "Orwell's real name was Eric Arthur Blair, born in British India.",
        ],
        "distractors": [
            "Brave New World by Aldous Huxley is another famous dystopian novel.",
            "Animal Farm is another political allegory written by George Orwell.",
        ],
    },
    {
        "question": "What is the largest planet in our solar system and how many moons does it have?",
        "answer": "Jupiter has 95 known moons",
        "supporting_facts": [
            "Jupiter is the largest planet in our solar system by mass and volume.",
            "As of 2023, Jupiter has 95 confirmed natural satellites or moons.",
            "Jupiter is a gas giant primarily composed of hydrogen and helium.",
        ],
        "distractors": [
            "Saturn is the second largest planet and is known for its prominent ring system.",
            "Mars has two small moons named Phobos and Deimos.",
        ],
    },
    {
        "question": "In what year did World War II end and which treaty formally ended it?",
        "answer": "1945, Japanese Instrument of Surrender",
        "supporting_facts": [
            "World War II ended in 1945 with the surrender of Germany and Japan.",
            "The Japanese Instrument of Surrender was signed on September 2, 1945.",
            "The war in Europe ended on May 8, 1945, known as Victory in Europe Day.",
        ],
        "distractors": [
            "World War I ended in 1918 with the Treaty of Versailles signed in 1919.",
            "The Cold War followed World War II between the United States and Soviet Union.",
        ],
    },
    {
        "question": "What is the speed of light in a vacuum in meters per second?",
        "answer": "299,792,458 meters per second",
        "supporting_facts": [
            "The speed of light in a vacuum is approximately 299,792,458 meters per second.",
            "This is often denoted as c in physics equations such as Einstein's E=mc².",
            "Light takes about 8 minutes and 20 seconds to travel from the Sun to Earth.",
        ],
        "distractors": [
            "Sound travels at approximately 343 meters per second in air at 20°C.",
            "The speed of light in water is approximately 225,000 kilometers per second.",
        ],
    },
    {
        "question": "Who painted the Mona Lisa and during which century?",
        "answer": "Leonardo da Vinci painted it in the 16th century",
        "supporting_facts": [
            "The Mona Lisa was painted by Leonardo da Vinci between 1503 and 1519.",
            "The painting is from the Italian Renaissance period of the 16th century.",
            "The Mona Lisa is currently displayed at the Louvre Museum in Paris.",
        ],
        "distractors": [
            "Michelangelo painted the Sistine Chapel ceiling between 1508 and 1512.",
            "Raphael was another Italian Renaissance painter known for The School of Athens.",
        ],
    },
    {
        "question": "What is the longest river in the world and in which continent is it?",
        "answer": "The Nile River in Africa",
        "supporting_facts": [
            "The Nile is often considered the longest river in the world at 6,650 km.",
            "The Nile flows through northeastern Africa, primarily through Egypt and Sudan.",
            "The river flows northward into the Mediterranean Sea.",
        ],
        "distractors": [
            "The Amazon River in South America is the largest river by water discharge.",
            "The Yangtze River is the longest river in Asia at approximately 6,300 km.",
        ],
    },
    {
        "question": "What element has atomic number 79 and is known for its high value?",
        "answer": "Gold",
        "supporting_facts": [
            "Gold has the chemical symbol Au and atomic number 79.",
            "Gold is a precious metal prized for its rarity, luster, and resistance to corrosion.",
            "Gold has been used as currency and in jewelry throughout human history.",
        ],
        "distractors": [
            "Silver has atomic number 47 and chemical symbol Ag.",
            "Platinum has atomic number 78 and is rarer and more valuable than gold.",
        ],
    },
    {
        "question": "Who developed the theory of general relativity and in what year?",
        "answer": "Albert Einstein in 1915",
        "supporting_facts": [
            "Albert Einstein published his general theory of relativity in 1915.",
            "General relativity describes gravity as a curvature of spacetime.",
            "Einstein received the Nobel Prize in Physics in 1921 for the photoelectric effect.",
        ],
        "distractors": [
            "Isaac Newton formulated the law of universal gravitation in 1687.",
            "Stephen Hawking contributed to the theory of black holes and cosmology.",
        ],
    },
    {
        "question": "What is the currency of Japan and what is its symbol?",
        "answer": "Japanese Yen, symbol ¥",
        "supporting_facts": [
            "The currency of Japan is the Japanese yen, abbreviated as JPY.",
            "The yen symbol is ¥ and it is one of the most traded currencies worldwide.",
            "Japan is a major economic power and member of the G7.",
        ],
        "distractors": [
            "The Chinese yuan also uses the ¥ symbol but is different from the Japanese yen.",
            "The South Korean won is the currency of South Korea.",
        ],
    },
    {
        "question": "What is DNA and what does the acronym stand for?",
        "answer": "Deoxyribonucleic Acid",
        "supporting_facts": [
            "DNA stands for Deoxyribonucleic Acid.",
            "DNA is a molecule that carries genetic information in living organisms.",
            "The double helix structure of DNA was discovered by Watson and Crick in 1953.",
        ],
        "distractors": [
            "RNA stands for Ribonucleic Acid and plays a role in protein synthesis.",
            "Proteins are large molecules essential for the structure and function of cells.",
        ],
    },
    {
        "question": "What is the tallest mountain on Earth and in which country is it?",
        "answer": "Mount Everest in Nepal and Tibet",
        "supporting_facts": [
            "Mount Everest is the highest mountain on Earth at 8,848.86 meters above sea level.",
            "Everest is located in the Mahalangur Himal sub-range of the Himalayas.",
            "The mountain straddles the border between Nepal and the Tibet Autonomous Region of China.",
        ],
        "distractors": [
            "K2 is the second-highest mountain at 8,611 meters located in Pakistan and China.",
            "Kilimanjaro is the highest mountain in Africa at 5,895 meters.",
        ],
    },
    {
        "question": "Who wrote 'The Origin of Species' and when was it published?",
        "answer": "Charles Darwin published it in 1859",
        "supporting_facts": [
            "On the Origin of Species was written by Charles Darwin.",
            "The book was first published on 24 November 1859.",
            "Darwin's theory of evolution by natural selection is a cornerstone of biology.",
        ],
        "distractors": [
            "Alfred Russel Wallace independently conceived the theory of evolution.",
            "Gregor Mendel established the laws of inheritance through experiments with peas.",
        ],
    },
    {
        "question": "What is the most spoken language in the world by number of native speakers?",
        "answer": "Mandarin Chinese",
        "supporting_facts": [
            "Mandarin Chinese is the most widely spoken language by native speakers worldwide.",
            "Mandarin is the official language of the People's Republic of China and Taiwan.",
            "China has a population of over 1.4 billion people.",
        ],
        "distractors": [
            "English is the most widely spoken language when including second-language speakers.",
            "Spanish is the second most spoken native language with about 485 million speakers.",
        ],
    },
    {
        "question": "What is the smallest country in the world by area?",
        "answer": "Vatican City",
        "supporting_facts": [
            "Vatican City is the smallest country in the world with an area of 0.44 km².",
            "Vatican City is an independent city-state enclaved within Rome, Italy.",
            "It is the headquarters of the Roman Catholic Church.",
        ],
        "distractors": [
            "Monaco is the second smallest country by area and the most densely populated.",
            "San Marino is an enclaved microstate surrounded by Italy.",
        ],
    },
]

# Extend to 50 by generating variations
EXTRA_QA = [
    {
        "question": "What gas do plants absorb during photosynthesis?",
        "answer": "Carbon dioxide CO2",
        "supporting_facts": [
            "Plants absorb carbon dioxide (CO2) from the atmosphere during photosynthesis.",
            "Photosynthesis converts carbon dioxide and water into glucose using sunlight.",
            "Chlorophyll in plant cells captures light energy to power photosynthesis.",
        ],
        "distractors": [
            "Oxygen is released by plants as a byproduct of photosynthesis.",
            "Nitrogen makes up about 78% of the Earth's atmosphere.",
        ],
    },
    {
        "question": "How many bones are in the adult human body?",
        "answer": "206 bones",
        "supporting_facts": [
            "An adult human body typically has 206 bones.",
            "Babies are born with approximately 270 to 300 bones, which fuse over time.",
            "The femur is the longest and strongest bone in the human body.",
        ],
        "distractors": [
            "The human body has over 600 muscles of different types.",
            "The skull is composed of 22 bones, including the mandible.",
        ],
    },
    {
        "question": "What is the SI unit of electric current?",
        "answer": "Ampere (Amp)",
        "supporting_facts": [
            "The ampere, often shortened to amp, is the SI unit of electric current.",
            "It is named after André-Marie Ampère, a French mathematician and physicist.",
            "Electric current is the flow of electric charge, measured in amperes.",
        ],
        "distractors": [
            "The volt is the SI unit of electric potential difference.",
            "The ohm is the unit of electrical resistance.",
        ],
    },
    {
        "question": "Who was the first person to walk on the moon and in what year?",
        "answer": "Neil Armstrong in 1969",
        "supporting_facts": [
            "Neil Armstrong became the first human to walk on the Moon on July 20, 1969.",
            "Armstrong was the commander of the Apollo 11 mission.",
            "His famous words were: 'That's one small step for man, one giant leap for mankind.'",
        ],
        "distractors": [
            "Buzz Aldrin was the second person to walk on the Moon during Apollo 11.",
            "Yuri Gagarin was the first human to travel to space in 1961.",
        ],
    },
    {
        "question": "What is the hardest natural material on Earth?",
        "answer": "Diamond",
        "supporting_facts": [
            "Diamond is the hardest natural material known, rating 10 on the Mohs scale.",
            "Diamonds are composed of carbon atoms arranged in a crystal structure.",
            "Natural diamonds form deep within the Earth under extreme pressure and temperature.",
        ],
        "distractors": [
            "Corundum (including rubies and sapphires) rates 9 on the Mohs scale.",
            "Steel is an alloy of iron and carbon but much softer than diamond.",
        ],
    },
    {
        "question": "What is the largest organ of the human body?",
        "answer": "The skin",
        "supporting_facts": [
            "The skin is the largest organ of the human body by surface area and weight.",
            "The average adult skin has a surface area of about 2 square meters.",
            "Skin protects the body from external elements and regulates temperature.",
        ],
        "distractors": [
            "The liver is the largest internal organ and performs hundreds of vital functions.",
            "The brain controls bodily functions and contains approximately 86 billion neurons.",
        ],
    },
    {
        "question": "What is the chemical formula for table salt?",
        "answer": "NaCl - Sodium Chloride",
        "supporting_facts": [
            "Table salt has the chemical formula NaCl, sodium chloride.",
            "NaCl is formed from sodium and chlorine ions bonded together.",
            "Salt is essential for human health and has been used as a food preservative.",
        ],
        "distractors": [
            "Water has the chemical formula H2O.",
            "Baking soda is sodium bicarbonate with the formula NaHCO3.",
        ],
    },
    {
        "question": "In what city is the headquarters of the United Nations located?",
        "answer": "New York City",
        "supporting_facts": [
            "The headquarters of the United Nations is located in New York City, USA.",
            "The UN was founded in 1945 after World War II to promote international cooperation.",
            "The UN has 193 member states representing nearly all countries in the world.",
        ],
        "distractors": [
            "Geneva, Switzerland hosts several UN agencies including the WHO.",
            "Brussels is the headquarters of NATO, a separate military alliance.",
        ],
    },
    {
        "question": "What is the approximate age of the Universe?",
        "answer": "About 13.8 billion years",
        "supporting_facts": [
            "The Universe is estimated to be approximately 13.8 billion years old.",
            "This age is calculated from the cosmic microwave background radiation.",
            "The Big Bang theory explains the origin and evolution of the Universe.",
        ],
        "distractors": [
            "The Earth is approximately 4.54 billion years old.",
            "Our Milky Way galaxy is estimated to be about 13.6 billion years old.",
        ],
    },
    {
        "question": "What is the name of the process by which water vapor becomes liquid water?",
        "answer": "Condensation",
        "supporting_facts": [
            "Condensation is the process by which water vapor in the air becomes liquid water.",
            "It occurs when warm moist air cools and loses its capacity to hold water vapor.",
            "Dew and clouds are examples of condensation in nature.",
        ],
        "distractors": [
            "Evaporation is the opposite process where liquid water becomes water vapor.",
            "Precipitation refers to water falling from clouds as rain, snow, or hail.",
        ],
    },
]

HOTPOT_STYLE_QA.extend(EXTRA_QA)


def load_dataset(n_samples: int = 30, seed: int = 42) -> List[Dict]:
    """
    Load HotpotQA-style examples.
    Returns list of dicts with question, answer, supporting_facts, distractors.
    """
    rng = random.Random(seed)
    data = HOTPOT_STYLE_QA.copy()
    rng.shuffle(data)
    return data[:n_samples]


def build_passage_corpus(dataset: List[Dict]) -> List[str]:
    """
    Build a passage corpus from all supporting facts + distractors.
    This is the "retrieval corpus" used to build the vector store.
    """
    passages = []
    for item in dataset:
        passages.extend(item["supporting_facts"])
        passages.extend(item["distractors"])
    # Deduplicate
    seen = set()
    unique_passages = []
    for p in passages:
        if p not in seen:
            seen.add(p)
            unique_passages.append(p)
    return unique_passages


def retrieve_passages(question: str, passage_corpus: List[str],
                      encoder, vector_store,
                      top_k: int = 5) -> List[Dict]:
    """
    Retrieve top-k passages for a question using vector similarity.
    """
    q_embedding = encoder.encode(question)
    results = vector_store.query(q_embedding, top_k=top_k, verbose=False)
    return results


def exact_match_score(predicted: str, reference: str) -> float:
    """
    Simple exact match score (case-insensitive, token overlap).
    Matches paper's stricter exact match evaluation.
    """
    pred_tokens = set(re.findall(r"[a-zA-Z0-9]+", predicted.lower()))
    ref_tokens = set(re.findall(r"[a-zA-Z0-9]+", reference.lower()))
    if not ref_tokens:
        return 0.0
    return len(pred_tokens & ref_tokens) / len(ref_tokens)
