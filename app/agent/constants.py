from typing import Any

# spaCy label to custom entity type mapping (global)
SPACY_LABEL_MAP: dict[str, str] = {
    "PER": "character",
    "LOC": "location",
    "GPE": "location",
    "FAC": "location",
    "ORG": "faction",
    "MISC": "object",
    "PRODUCT": "object",
    "EVENT": "event",
}


# Physical state indicators patterns (italian)
STATE_PATTERNS: dict[str, dict[str, Any]] = {

    # Physical
    "ferito|ferita|colpito|colpita": {
        "state_key": "wounded", "category": "physical",
        "implications": ["reduced_mobility", "reduced_combat"],
    },
    "morto|morta|ucciso|uccisa|cadavere": {
        "state_key": "dead", "category": "physical",
        "implications": ["cannot_act", "cannot_speak", "permanent"],
    },
    "avvelenato|avvelenata": {
        "state_key": "poisoned", "category": "physical",
        "implications": ["gradual_health_loss", "reduced_strength"],
    },
    "incosciente|svenuto|svenuta|privo di sensi": {
        "state_key": "unconscious", "category": "physical",
        "implications": ["cannot_act", "cannot_perceive", "vulnerable"],
    },
    "stanco|stanca|esausto|esausta|sfinito|sfinita": {
        "state_key": "exhausted", "category": "physical",
        "implications": ["reduced_strength", "cannot_sprint"],
    },
    "legato|legata|incatenato|incatenata|prigioniero|prigioniera": {
        "state_key": "restrained", "category": "physical",
        "implications": ["cannot_move", "cannot_flee"],
    },

    # Structural
    "distrutto|distrutta|in rovina|crollato|crollata": {
        "state_key": "destroyed", "category": "structural",
        "implications": ["impassable", "cannot_use"],
    },
    "in fiamme|brucia|bruciando|incendio": {
        "state_key": "burning", "category": "structural",
        "implications": ["dangerous", "spreading"],
    },
    "danneggiato|danneggiata|rotto|rotta": {
        "state_key": "damaged", "category": "structural",
        "implications": ["reduced_function"],
    },
    "abbandonato|abbandonata|deserto|deserta": {
        "state_key": "abandoned", "category": "structural",
        "implications": ["deteriorating", "possibly_dangerous"],
    },
    "fortificato|fortificata|protetto|protetta|barricato|barricata": {
        "state_key": "fortified", "category": "structural",
        "implications": ["hard_to_breach", "defended"],
    },

    # Mental
    "spaventato|spaventata|terrorizzato|terrorizzata|impaurito|impaurita": {
        "state_key": "afraid", "category": "mental",
        "implications": ["may_flee", "reduced_courage"],
    },
    "furioso|furiosa|infuriato|infuriata|rabbioso|rabbiosa": {
        "state_key": "enraged", "category": "mental",
        "implications": ["increased_aggression", "reduced_judgment"],
    },
    "confuso|confusa|disorientato|disorientata": {
        "state_key": "confused", "category": "mental",
        "implications": ["may_act_randomly", "reduced_perception"],
    },
}


# Relationship verbs/patterns (italian)
RELATIONSHIP_PATTERNS: dict[str, str] = {
    r"(?:si trova|entra|arriva|cammina verso|raggiunge)\s+(?:a|al|alla|nel|nella|nei|nelle|in)\s+": "LOCATED_AT",
    r"(?:possiede|tiene|porta|impugna|brandisce|afferra|prende)\s+": "CARRIES",
    r"(?:alleato|alleata|amico|amica|compagno|compagna)\s+di\s+": "ALLIED_TO",
    r"(?:nemico|nemica|ostile|avversario|avversaria)\s+di\s+": "HOSTILE_TO",
    r"(?:membro|parte|appartenente)\s+(?:di|del|della|dei|delle|dello)\s+": "MEMBER_OF",
    r"(?:figlio|figlia|padre|madre|fratello|sorella|marito|moglie)\s+di\s+": "FAMILY_OF",
    r"(?:protegge|difende|sorveglia)\s+": "PROTECTS",
    r"(?:segue|accompagna|scorta)\s+": "FOLLOWS",
}

VERB_TO_RELATIONSHIP: dict[str, str] = {
    "attaccare": "HOSTILE_TO", "combattere": "HOSTILE_TO", "odiare": "HOSTILE_TO",
    "aiutare": "ALLIED_TO", "proteggere": "PROTECTS", "difendere": "PROTECTS",
    "seguire": "FOLLOWS", "accompagnare": "FOLLOWS", "scortare": "FOLLOWS",
    "amare": "LOVES", "sposare": "MARRIED_TO",
    "possedere": "OWNS", "portare": "CARRIES", "impugnare": "CARRIES",
    "guidare": "LEADS", "comandare": "LEADS", "governare": "LEADS",
    "tradire": "BETRAYED", "ingannare": "DECEIVES",
    "uccidere": "KILLED", "ferire": "WOUNDED",
}


# Event type detection (italian)
EVENT_PATTERNS: dict[str, str] = {
    r"(?:combatte|attacca|colpisce|spara|uccide|ferisce|pugna)": "combat",
    r"(?:scopre|trova|nota|vede|osserva|avvista)": "discovery",
    r"(?:dice|chiede|risponde|grida|sussurra|parla|racconta)": "dialogue",
    r"(?:cammina|corre|fugge|viaggia|si dirige|cavalca|parte|arriva)": "travel",
    r"(?:muore|cade|perisce|soccombe)": "death",
    r"(?:costruisce|ripara|crea|assembla)": "construction",
    r"(?:apre|chiude|sblocca|rompe|forza)": "interaction",
}

# Know about something detection (italian)
KNOW_PATTERNS: dict[str, Any] = [
    (r"(?:sa|sapeva|scopre|scopri|apprende|capisce|viene a sapere)\s+(?:che|di|del|della)", "knows_about"),
    (r"(?:sospetta|dubita|teme)\s+(?:che|di)", "suspects"),
    (r"(?:vede|osserva|assiste|testimonia)", "witnessed"),
]
