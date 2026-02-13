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

    # Physical - health
    r"ferito|ferita|colpito|colpita|sanguinante|sanguina": {
        "state_key": "wounded", 
        "category": "physical",
        "implications": ["reduced_mobility", "reduced_combat"],
    },
    r"gravemente ferito|gravemente ferita|agonizzante|in fin di vita|moribondo|moribonda": {
        "state_key": "critically_wounded", 
        "category": "physical",
        "implications": ["cannot_move", "cannot_fight", "needs_immediate_help"],
    },
    r"morto|morta|ucciso|uccisa|cadavere|deceduto|deceduta|perito|perita|defunto|defunta": {
        "state_key": "dead", 
        "category": "physical",
        "implications": ["cannot_act", "cannot_speak", "permanent"],
    },
    r"avvelenato|avvelenata|intossicato|intossicata": {
        "state_key": "poisoned", 
        "category": "physical",
        "implications": ["gradual_health_loss", "reduced_strength"],
    },
    r"malato|malata|infetto|infetta|febbricitante|contagiato|contagiata": {
        "state_key": "sick", 
        "category": "physical",
        "implications": ["reduced_strength", "contagious", "needs_rest"],
    },
    r"incosciente|svenuto|svenuta|privo di sensi|priva di sensi|tramortito|tramortita": {
        "state_key": "unconscious",
        "category": "physical",
        "implications": ["cannot_act", "cannot_perceive", "vulnerable"],
    },
    r"stanco|stanca|esausto|esausta|sfinito|sfinita|affaticato|affaticata|spossato|spossata": {
        "state_key": "exhausted",
        "category": "physical",
        "implications": ["reduced_strength", "cannot_sprint"],
    },
    r"affamato|affamata|denutrito|denutrita": {
        "state_key": "starving",
        "category": "physical",
        "implications": ["reduced_strength", "reduced_focus"],
    },
    r"assetato|assetata|disidratato|disidratata": {
        "state_key": "dehydrated",
        "category": "physical",
        "implications": ["reduced_endurance", "confusion"],
    },
    r"cieco|cieca|accecato|accecata|non ci vede": {
        "state_key": "blinded",
        "category": "physical",
        "implications": ["cannot_see", "reduced_combat", "vulnerable"],
    },
    r"sordo|sorda|assordato|assordata": {
        "state_key": "deafened",
        "category": "physical",
        "implications": ["cannot_hear", "reduced_perception"],
    },
    r"paralizzato|paralizzata|immobilizzato|immobilizzata": {
        "state_key": "paralyzed",
        "category": "physical",
        "implications": ["cannot_move", "cannot_fight", "vulnerable"],
    },
    r"morsicato|morsicata|morso|morsa": {
        "state_key": "bitten",
        "category": "physical",
        "implications": ["possible_infection", "wounded"],
    },

    # Physical - restraint
    r"legato|legata|incatenato|incatenata|prigioniero|prigioniera|imprigionato|imprigionata|rinchiuso|rinchiusa": {
        "state_key": "restrained",
        "category": "physical",
        "implications": ["cannot_move", "cannot_flee"],
    },
    r"intrappolato|intrappolata|bloccato|bloccata|incastrato|incastrata": {
        "state_key": "trapped",
        "category": "physical",
        "implications": ["cannot_move", "needs_help"],
    },

    # Physical - enhancement
    r"guarito|guarita|curato|curata|ristabilito|ristabilita": {
        "state_key": "healed",
        "category": "physical",
        "implications": ["full_mobility", "full_combat"],
    },
    r"armato|armata|equipaggiato|equipaggiata": {
        "state_key": "armed",
        "category": "physical",
        "implications": ["can_fight", "dangerous"],
    },
    r"disarmato|disarmata|indifeso|indifesa": {
        "state_key": "unarmed",
        "category": "physical",
        "implications": ["reduced_combat", "vulnerable"],
    },

    # Structural
    r"distrutto|distrutta|in rovina|crollato|crollata|raso al suolo|demolito|demolita": {
        "state_key": "destroyed",
        "category": "structural",
        "implications": ["impassable", "cannot_use"],
    },
    r"in fiamme|brucia|bruciando|incendio|avvolto dalle fiamme|avvolta dalle fiamme": {
        "state_key": "burning",
        "category": "structural",
        "implications": ["dangerous", "spreading"],
    },
    r"allagato|allagata|sommerso|sommersa|inondato|inondata": {
        "state_key": "flooded",
        "category": "structural",
        "implications": ["difficult_passage", "damaged_contents"],
    },
    r"danneggiato|danneggiata|rotto|rotta|malandato|malandata|fatiscente": {
        "state_key": "damaged",
        "category": "structural",
        "implications": ["reduced_function"],
    },
    r"abbandonato|abbandonata|deserto|deserta|disabitato|disabitata": {
        "state_key": "abandoned",
        "category": "structural",
        "implications": ["deteriorating", "possibly_dangerous"],
    },
    r"fortificato|fortificata|protetto|protetta|barricato|barricata|blindato|blindata": {
        "state_key": "fortified",
        "category": "structural",
        "implications": ["hard_to_breach", "defended"],
    },
    r"assediato|assediata|circondato|circondata|sotto assedio": {
        "state_key": "besieged",
        "category": "structural",
        "implications": ["no_supplies", "under_attack"],
    },
    r"sbarrato|sbarrata|chiuso a chiave|sigillato|sigillata|serrato|serrata": {
        "state_key": "locked",
        "category": "structural",
        "implications": ["cannot_enter", "needs_key_or_force"],
    },
    r"nascosto|nascosta|occultato|occultata|camuffato|camuffata|mimetizzato|mimetizzata": {
        "state_key": "hidden",
        "category": "structural",
        "implications": ["hard_to_find", "requires_search"],
    },

    # Mental - negative
    r"spaventato|spaventata|terrorizzato|terrorizzata|impaurito|impaurita|atterrito|atterrita": {
        "state_key": "afraid",
        "category": "mental",
        "implications": ["may_flee", "reduced_courage"],
    },
    r"furioso|furiosa|infuriato|infuriata|rabbioso|rabbiosa|irato|irata": {
        "state_key": "enraged",
        "category": "mental",
        "implications": ["increased_aggression", "reduced_judgment"],
    },
    r"confuso|confusa|disorientato|disorientata|frastornato|frastornata|stordito|stordita": {
        "state_key": "confused",
        "category": "mental",
        "implications": ["may_act_randomly", "reduced_perception"],
    },
    r"disperato|disperata|senza speranza|abbattuto|abbattuta|demoralizzato|demoralizzata": {
        "state_key": "desperate",
        "category": "mental",
        "implications": ["reckless_behavior", "reduced_morale"],
    },
    r"impazzito|impazzita|folle|pazzo|pazza|delirante|fuori di s[eé]": {
        "state_key": "insane",
        "category": "mental",
        "implications": ["unpredictable", "dangerous", "cannot_reason"],
    },
    r"traumatizzato|traumatizzata|sotto shock|sconvolto|sconvolta": {
        "state_key": "traumatized",
        "category": "mental",
        "implications": ["reduced_function", "flashbacks", "needs_support"],
    },
    r"addolorato|addolorata|in lutto|affranto|affranta|distrutto dal dolore|distrutta dal dolore": {
        "state_key": "grieving",
        "category": "mental",
        "implications": ["reduced_focus", "emotional_vulnerability"],
    },
    r"sospettoso|sospettosa|diffidente|paranoico|paranoica": {
        "state_key": "suspicious",
        "category": "mental",
        "implications": ["distrusts_others", "hypervigilant"],
    },

    # Mental - positive
    r"determinato|determinata|risoluto|risoluta|deciso|decisa": {
        "state_key": "determined",
        "category": "mental",
        "implications": ["increased_willpower", "hard_to_dissuade"],
    },
    r"coraggioso|coraggiosa|impavido|impavida|valoroso|valorosa": {
        "state_key": "brave",
        "category": "mental",
        "implications": ["resistance_to_fear", "inspires_others"],
    },

    # Social
    r"tradito|tradita|pugnalato alle spalle": {
        "state_key": "betrayed",
        "category": "social",
        "implications": ["distrusts_betrayer", "emotional_damage"],
    },
    r"esiliato|esiliata|bandito|bandita|cacciato|cacciata|espulso|espulsa": {
        "state_key": "exiled",
        "category": "social",
        "implications": ["cannot_return", "alone"],
    },
    r"rispettato|rispettata|ammirato|ammirata|venerato|venerata": {
        "state_key": "respected",
        "category": "social",
        "implications": ["influence_over_others", "leadership"],
    },
    r"odiato|odiata|disprezzato|disprezzata|temuto|temuta": {
        "state_key": "feared",
        "category": "social",
        "implications": ["intimidation", "isolation"],
    },
    r"indebitato|indebitata|in debito": {
        "state_key": "indebted",
        "category": "social",
        "implications": ["owes_favor", "can_be_leveraged"],
    },

    # Possession
    r"derubato|derubata|svaligiato|svaligiata|privato di tutto|priva di tutto": {
        "state_key": "robbed",
        "category": "possession",
        "implications": ["lost_possessions", "vulnerable"],
    },
    r"ricco|ricca|benestante|facoltoso|facoltosa": {
        "state_key": "wealthy",
        "category": "possession",
        "implications": ["has_resources", "target_for_theft"],
    },

    # Environmental
    r"al buio|nell'oscurit[aà]|buio pesto|tenebre": {
        "state_key": "in_darkness",
        "category": "environmental",
        "implications": ["reduced_visibility", "cannot_see"],
    },
    r"sotto la pioggia|piove|diluvio|temporale|tempesta": {
        "state_key": "storming",
        "category": "environmental",
        "implications": ["reduced_visibility", "difficult_travel"],
    },
    r"nevica|sotto la neve|ghiacciato|ghiacciata|gelato|gelata|congelato|congelata": {
        "state_key": "frozen",
        "category": "environmental",
        "implications": ["hypothermia_risk", "slippery", "reduced_mobility"],
    },
    r"al sicuro|in salvo|protetto|protetta|al riparo": {
        "state_key": "safe",
        "category": "environmental",
        "implications": ["can_rest", "no_immediate_threat"],
    },
    r"in pericolo|minacciato|minacciata|a rischio": {
        "state_key": "endangered",
        "category": "environmental",
        "implications": ["needs_escape", "time_pressure"],
    },

    # Knowledge
    r"ignaro|ignara|inconsapevole|non sa|non sanno|non sospetta": {
        "state_key": "unaware",
        "category": "knowledge",
        "implications": ["can_be_surprised", "vulnerable_to_deception"],
    },
    r"informato|informata|al corrente|consapevole|sa tutto|sa bene": {
        "state_key": "informed",
        "category": "knowledge",
        "implications": ["cannot_be_deceived_easily", "strategic_advantage"],
    },
    r"ingannato|ingannata|raggirato|raggirata|manipolato|manipolata": {
        "state_key": "deceived",
        "category": "knowledge",
        "implications": ["acting_on_false_info", "vulnerable"],
    },
}


# Relationship verbs/patterns (italian)
RELATIONSHIP_PATTERNS: dict[str, str] = {
    # Location
    r"(?:si trova|entra|arriva|cammina verso|raggiunge|si rifugia|si nasconde)\s+(?:a|al|alla|nel|nella|nei|nelle|in|dentro)\s+": "LOCATED_AT",
    r"(?:vive|abita|risiede|dimora)\s+(?:a|al|alla|nel|nella|in|presso)\s+": "LIVES_AT",
    # Possession
    r"(?:possiede|tiene|porta|impugna|brandisce|afferra|prende|raccoglie|recupera)\s+": "CARRIES",
    r"(?:indossa|veste|ha addosso)\s+": "WEARS",
    # Alliance/Friendship
    r"(?:alleato|alleata|amico|amica|compagno|compagna|complice)\s+di\s+": "ALLIED_TO",
    r"(?:si allea|stringe un patto|fa un accordo)\s+con\s+": "ALLIED_TO",
    # Hostility
    r"(?:nemico|nemica|ostile|avversario|avversaria|rivale)\s+di\s+": "HOSTILE_TO",
    r"(?:odia|detesta|disprezza|combatte contro)\s+": "HOSTILE_TO",
    # Membership
    r"(?:membro|parte|appartenente|affiliato|affiliata)\s+(?:di|del|della|dei|delle|dello)\s+": "MEMBER_OF",
    r"(?:si unisce|entra a far parte|aderisce)\s+(?:a|al|alla|del|della)\s+": "MEMBER_OF",
    # Family
    r"(?:figlio|figlia)\s+di\s+": "CHILD_OF",
    r"(?:padre|madre|genitore)\s+di\s+": "PARENT_OF",
    r"(?:fratello|sorella)\s+di\s+": "SIBLING_OF",
    r"(?:marito|moglie|sposo|sposa|compagno|compagna)\s+di\s+": "MARRIED_TO",
    # Protection/Following
    r"(?:protegge|difende|sorveglia|fa la guardia)\s+": "PROTECTS",
    r"(?:segue|accompagna|scorta|affianca)\s+": "FOLLOWS",
    # Leadership
    r"(?:comanda|guida|capeggia|governa)\s+": "LEADS",
    r"(?:obbedisce|risponde|serve|è al servizio)\s+(?:a|di)\s+": "SERVES",
    # Trust/Distrust
    r"(?:si fida|ha fiducia)\s+(?:di|in)\s+": "TRUSTS",
    r"(?:non si fida|diffida|sospetta)\s+di\s+": "DISTRUSTS",
}

VERB_TO_RELATIONSHIP: dict[str, str] = {
    # Hostility
    "attaccare": "HOSTILE_TO", "combattere": "HOSTILE_TO", "odiare": "HOSTILE_TO",
    "aggredire": "HOSTILE_TO", "assalire": "HOSTILE_TO", "minacciare": "HOSTILE_TO",
    # Alliance/Help
    "aiutare": "ALLIED_TO", "soccorrere": "ALLIED_TO", "assistere": "ALLIED_TO",
    "proteggere": "PROTECTS", "difendere": "PROTECTS", "scudare": "PROTECTS",
    # Following
    "seguire": "FOLLOWS", "accompagnare": "FOLLOWS", "scortare": "FOLLOWS",
    "pedinare": "FOLLOWS", "inseguire": "FOLLOWS",
    # Love/Marriage
    "amare": "LOVES", "sposare": "MARRIED_TO",
    # Possession
    "possedere": "OWNS", "portare": "CARRIES", "impugnare": "CARRIES",
    "brandire": "CARRIES", "raccogliere": "CARRIES",
    # Leadership
    "guidare": "LEADS", "comandare": "LEADS", "governare": "LEADS",
    "capeggiare": "LEADS", "dirigere": "LEADS",
    # Betrayal/Deception
    "tradire": "BETRAYED", "ingannare": "DECEIVES", "mentire": "DECEIVES",
    "manipolare": "DECEIVES", "raggirare": "DECEIVES",
    # Violence
    "uccidere": "KILLED", "ammazzare": "KILLED", "assassinare": "KILLED",
    "eliminare": "KILLED", "giustiziare": "KILLED",
    "ferire": "WOUNDED", "colpire": "WOUNDED", "pugnalare": "WOUNDED",
    "sparare": "WOUNDED", "tagliare": "WOUNDED",
    # Rescue
    "salvare": "SAVED", "liberare": "SAVED", "riscattare": "SAVED",
    # Teaching/Learning
    "insegnare": "TEACHES", "addestrare": "TEACHES",
    # Capture
    "catturare": "CAPTURED", "imprigionare": "CAPTURED", "rapire": "CAPTURED",
}


# Event type detection (italian)
EVENT_PATTERNS: dict[str, str] = {
    # Combat
    r"(?:combatte|attacca|colpisce|spara|uccide|ferisce|pugna|aggredisce|assale|pugnala|trafigge|decapita)": "combat",
    # Discovery
    r"(?:scopre|trova|nota|vede|osserva|avvista|individua|scorge|riconosce|intravede)": "discovery",
    # Dialogue
    r"(?:dice|chiede|risponde|grida|sussurra|parla|racconta|confessa|rivela|supplica|implora|ordina|annuncia|avverte|minaccia)": "dialogue",
    # Travel
    r"(?:cammina|corre|fugge|viaggia|si dirige|cavalca|parte|arriva|raggiunge|si allontana|attraversa|percorre|si avvicina)": "travel",
    # Death
    r"(?:muore|cade morto|cade morta|perisce|soccombe|spira|esala l'ultimo respiro)": "death",
    # Construction
    r"(?:costruisce|ripara|crea|assembla|edifica|erige|fortifica|barrica)": "construction",
    # Interaction
    r"(?:apre|chiude|sblocca|rompe|forza|attiva|disattiva|accende|spegne)": "interaction",
    # Social
    r"(?:si allea|stringe un patto|tradisce|si unisce|abbandona|esilia|bandisce)": "social",
    # Emotional
    r"(?:piange|urla|ride|abbraccia|bacia|si dispera|implora|prega)": "emotional",
    # Stealth
    r"(?:si nasconde|si intrufola|spia|origlia|ruba|deruba|sottrae)": "stealth",
}

# Know about something detection (italian)
KNOW_PATTERNS: list[tuple[str, str]] = [
    (r"(?:sa|sapeva|scopre|scoprì|apprende|capisce|comprende|viene a sapere|realizza|si rende conto)\s+(?:che|di|del|della)", "knows_about"),
    (r"(?:sospetta|dubita|teme|intuisce|fiuta)\s+(?:che|di)", "suspects"),
    (r"(?:vede|osserva|assiste|testimonia|è testimone|nota con i propri occhi)", "witnessed"),
    (r"(?:non sa|ignora|è ignaro|è ignara|non sospetta|non immagina)", "unaware_of"),
    (r"(?:crede|è convinto|è convinta|pensa|ritiene)\s+(?:che|di)", "believes"),
    (r"(?:ricorda|rammenta|si ricorda|ha memoria)\s+(?:di|che|del|della)", "remembers"),
    (r"(?:mente|inganna|nasconde la verità|finge)\s+(?:a|con|su|riguardo)", "lies_about"),
]


# Proper noun stopwords (Italian words often POS-tagged as PROPN but not entities)
PROPN_STOPWORDS: set[str] = {
    "signore", "signora", "signor", "don", "donna", "sir",
    "re", "regina", "principe", "principessa",
    "capitano", "generale", "comandante", "tenente", "sergente", "soldato",
    "dottore", "dottoressa", "professore", "professoressa",
    "padre", "madre", "fratello", "sorella", "figlio", "figlia",
    "maestro", "maestra", "capo",
    "santo", "santa", "san",
    "lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica",
    "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno",
    "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",
}


# Negation lemmas (Italian)
NEGATION_LEMMAS: set[str] = {"non", "nemmeno", "neanche", "neppure", "mai", "mica"}


# Severity scoring by state category (defaults)
SEVERITY_BY_CATEGORY: dict[str, float] = {
    "physical": 0.7,
    "structural": 0.6,
    "mental": 0.5,
    "social": 0.5,
    "possession": 0.4,
    "environmental": 0.3,
    "knowledge": 0.3,
}

# Severity overrides for extreme states
SEVERITY_OVERRIDES: dict[str, float] = {
    "dead": 1.0,
    "critically_wounded": 0.9,
    "destroyed": 0.9,
    "burning": 0.8,
    "insane": 0.8,
    "paralyzed": 0.8,
    "unconscious": 0.7,
    "trapped": 0.7,
    "restrained": 0.7,
    "poisoned": 0.7,
    "besieged": 0.7,
}