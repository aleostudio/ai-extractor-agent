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


# ==============================================================================
# State patterns - italian
# ==============================================================================

STATE_PATTERNS: dict[str, dict[str, Any]] = {

    # Physical - health
    r"ferito|ferita|colpito|colpita|sanguinante|sanguina|leso|lesa|piagato|piagata|contuso|contusa|ammaccato|ammaccata|graffiato|graffiata|squarciato|squarciata|trafitto|trafitta|lesionato|lesionata": {
        "state_key": "wounded",
        "category": "physical",
        "implications": ["reduced_mobility", "reduced_combat"],
    },
    r"gravemente ferito|gravemente ferita|agonizzante|in fin di vita|moribondo|moribonda|in punto di morte|a un passo dalla morte|in agonia|quasi morto|quasi morta|più morto che vivo|più morta che viva": {
        "state_key": "critically_wounded",
        "category": "physical",
        "implications": ["cannot_move", "cannot_fight", "needs_immediate_help"],
    },
    r"morto|morta|ucciso|uccisa|cadavere|deceduto|deceduta|perito|perita|defunto|defunta|senza vita|esanime|spirato|spirata|decesso|decessa|estinto|estinta|ammazzato|ammazzata|assassinato|assassinata|trucidato|trucidato": {
        "state_key": "dead",
        "category": "physical",
        "implications": ["cannot_act", "cannot_speak", "permanent"],
    },
    r"avvelenato|avvelenata|intossicato|intossicata|contaminato|contaminata|drogato|drogata|narcotizzato|narcotizzata": {
        "state_key": "poisoned",
        "category": "physical",
        "implications": ["gradual_health_loss", "reduced_strength"],
    },
    r"malato|malata|infetto|infetta|febbricitante|contagiato|contagiata|ammalato|ammalata|debilitato|debilitata|indisposto|indisposta|sofferente": {
        "state_key": "sick",
        "category": "physical",
        "implications": ["reduced_strength", "contagious", "needs_rest"],
    },
    r"incosciente|svenuto|svenuta|privo di sensi|priva di sensi|tramortito|tramortita|in coma|esanime|privo di coscienza|priva di coscienza|non si muove|collassato|collassata": {
        "state_key": "unconscious",
        "category": "physical",
        "implications": ["cannot_act", "cannot_perceive", "vulnerable"],
    },
    r"stanco|stanca|esausto|esausta|sfinito|sfinita|affaticato|affaticata|spossato|spossata|distrutto dalla fatica|distrutta dalla fatica|provato|provata|logorato|logorata|allo stremo|a pezzi": {
        "state_key": "exhausted",
        "category": "physical",
        "implications": ["reduced_strength", "cannot_sprint"],
    },
    r"affamato|affamata|denutrito|denutrita|morto di fame|morta di fame|famelico|famelica|digiuno|a stomaco vuoto": {
        "state_key": "starving",
        "category": "physical",
        "implications": ["reduced_strength", "reduced_focus"],
    },
    r"assetato|assetata|disidratato|disidratata|morto di sete|morta di sete|riarso|riarsa": {
        "state_key": "dehydrated",
        "category": "physical",
        "implications": ["reduced_endurance", "confusion"],
    },
    r"cieco|cieca|accecato|accecata|non ci vede|ha perso la vista|senza vista|non vede nulla|non vede più": {
        "state_key": "blinded",
        "category": "physical",
        "implications": ["cannot_see", "reduced_combat", "vulnerable"],
    },
    r"sordo|sorda|assordato|assordata|non ci sente|ha perso l'udito|non sente nulla|non sente più": {
        "state_key": "deafened",
        "category": "physical",
        "implications": ["cannot_hear", "reduced_perception"],
    },
    r"paralizzato|paralizzata|immobilizzato|immobilizzata|non riesce a muoversi|pietrificato|pietrificata|rigido|rigida come un sasso": {
        "state_key": "paralyzed",
        "category": "physical",
        "implications": ["cannot_move", "cannot_fight", "vulnerable"],
    },
    r"morsicato|morsicata|morso|morsa|azzannato|azzannata|punto|punta|graffiato da|morsicatura": {
        "state_key": "bitten",
        "category": "physical",
        "implications": ["possible_infection", "wounded"],
    },

    # Physical - restraint
    r"legato|legata|incatenato|incatenata|prigioniero|prigioniera|imprigionato|imprigionata|rinchiuso|rinchiusa|ammanettato|ammanettata|imbavagliato|imbavagliata|in catene|in cella|dietro le sbarre|in carcere|detenuto|detenuta": {
        "state_key": "restrained",
        "category": "physical",
        "implications": ["cannot_move", "cannot_flee"],
    },
    r"intrappolato|intrappolata|bloccato|bloccata|incastrato|incastrata|in trappola|senza via d'uscita|senza uscita|non può uscire|non può scappare": {
        "state_key": "trapped",
        "category": "physical",
        "implications": ["cannot_move", "needs_help"],
    },

    # Physical - enhancement
    r"guarito|guarita|curato|curata|ristabilito|ristabilita|risanato|risanata|rimesso in sesto|rimessa in sesto|recuperato|recuperata|riprende le forze": {
        "state_key": "healed",
        "category": "physical",
        "implications": ["full_mobility", "full_combat"],
    },
    r"armato|armata|equipaggiato|equipaggiata|munito|munita|dotato di armi|dotata di armi|porta un'arma|ha una pistola|ha un fucile|ha una spada|ha un coltello|ha un'arma": {
        "state_key": "armed",
        "category": "physical",
        "implications": ["can_fight", "dangerous"],
    },
    r"disarmato|disarmata|indifeso|indifesa|senza armi|inerme|a mani nude|senza difese|vulnerabile": {
        "state_key": "unarmed",
        "category": "physical",
        "implications": ["reduced_combat", "vulnerable"],
    },

    # Structural
    r"distrutto|distrutta|in rovina|crollato|crollata|raso al suolo|demolito|demolita|annientato|annientata|devastato|devastata|sbriciolato|sbriciolata|ridotto in macerie|ridotta in macerie|polverizzato|polverizzata": {
        "state_key": "destroyed",
        "category": "structural",
        "implications": ["impassable", "cannot_use"],
    },
    r"in fiamme|brucia|bruciando|incendio|avvolto dalle fiamme|avvolta dalle fiamme|a fuoco|va a fuoco|prende fuoco|divampa|sta bruciando|ardente|infuocato|infuocata": {
        "state_key": "burning",
        "category": "structural",
        "implications": ["dangerous", "spreading"],
    },
    r"allagato|allagata|sommerso|sommersa|inondato|inondata|invaso dall'acqua|invasa dall'acqua|sotto acqua|sott'acqua": {
        "state_key": "flooded",
        "category": "structural",
        "implications": ["difficult_passage", "damaged_contents"],
    },
    r"danneggiato|danneggiata|rotto|rotta|malandato|malandata|fatiscente|malconcio|malconcia|logoro|logora|deteriorato|deteriorata|scassato|scassata|cadente|sgangherato|sgangherata": {
        "state_key": "damaged",
        "category": "structural",
        "implications": ["reduced_function"],
    },
    r"abbandonato|abbandonata|deserto|deserta|disabitato|disabitata|desolato|desolata|vuoto|vuota|spopolato|spopolata|fantasma|senza anima viva|senza nessuno": {
        "state_key": "abandoned",
        "category": "structural",
        "implications": ["deteriorating", "possibly_dangerous"],
    },
    r"fortificato|fortificata|protetto|protetta|barricato|barricata|blindato|blindata|rinforzato|rinforzata|presidiato|presidiata|munito|munita|difeso|difesa|corazzato|corazzata": {
        "state_key": "fortified",
        "category": "structural",
        "implications": ["hard_to_breach", "defended"],
    },
    r"assediato|assediata|circondato|circondata|sotto assedio|accerchiato|accerchiata|cinto d'assedio|cinta d'assedio|sotto tiro|sotto attacco": {
        "state_key": "besieged",
        "category": "structural",
        "implications": ["no_supplies", "under_attack"],
    },
    r"sbarrato|sbarrata|chiuso a chiave|sigillato|sigillata|serrato|serrata|sprangato|sprangata|bloccata la porta|bloccato l'accesso|inaccessibile": {
        "state_key": "locked",
        "category": "structural",
        "implications": ["cannot_enter", "needs_key_or_force"],
    },
    r"nascosto|nascosta|occultato|occultata|camuffato|camuffata|mimetizzato|mimetizzata|celato|celata|coperto|coperta|invisibile|sotterrato|sotterrata|sepolto|sepolta": {
        "state_key": "hidden",
        "category": "structural",
        "implications": ["hard_to_find", "requires_search"],
    },

    # Mental - negative
    r"spaventato|spaventata|terrorizzato|terrorizzata|impaurito|impaurita|atterrito|atterrita|ha paura|pieno di paura|piena di paura|inorridito|inorridita|tremante di paura|paralizzato dalla paura|paralizzata dalla paura|angosciato|angosciata|ansioso|ansiosa|in preda al panico|nel panico": {
        "state_key": "afraid",
        "category": "mental",
        "implications": ["may_flee", "reduced_courage"],
    },
    r"furioso|furiosa|infuriato|infuriata|rabbioso|rabbiosa|irato|irata|fuori di sé dalla rabbia|accecato dalla rabbia|accecata dalla rabbia|incazzato|incazzata|livido|livida di rabbia|indignato|indignata|adirato|adirata|collerico|collerica|inviperito|inviperita": {
        "state_key": "enraged",
        "category": "mental",
        "implications": ["increased_aggression", "reduced_judgment"],
    },
    r"confuso|confusa|disorientato|disorientata|frastornato|frastornata|stordito|stordita|perplesso|perplessa|smarrito|smarrita|intontito|intontita|sbigottito|sbigottita|sconcertato|sconcertata|interdetto|interdetta|spaesato|spaesata": {
        "state_key": "confused",
        "category": "mental",
        "implications": ["may_act_randomly", "reduced_perception"],
    },
    r"disperato|disperata|senza speranza|abbattuto|abbattuta|demoralizzato|demoralizzata|scoraggiato|scoraggiata|rassegnato|rassegnata|avvilito|avvilita|prostrato|prostrata|sconfortato|sconfortata|sfiduciato|sfiduciata": {
        "state_key": "desperate",
        "category": "mental",
        "implications": ["reckless_behavior", "reduced_morale"],
    },
    r"impazzito|impazzita|folle|pazzo|pazza|delirante|fuori di s[eé]|demente|squilibrato|squilibrata|alienato|alienata|dissennato|dissennata|farneticante|ha perso la ragione|fuori di testa": {
        "state_key": "insane",
        "category": "mental",
        "implications": ["unpredictable", "dangerous", "cannot_reason"],
    },
    r"traumatizzato|traumatizzata|sotto shock|sconvolto|sconvolta|scioccato|scioccata|devastato|devastata|provato emotivamente|provata emotivamente|scosso|scossa|stravolto|stravolta": {
        "state_key": "traumatized",
        "category": "mental",
        "implications": ["reduced_function", "flashbacks", "needs_support"],
    },
    r"addolorato|addolorata|in lutto|affranto|affranta|distrutto dal dolore|distrutta dal dolore|in lacrime|piange la perdita|sopraffatto dal dolore|sopraffatta dal dolore|straziato|straziata|inconsolabile|afflitto|afflitta": {
        "state_key": "grieving",
        "category": "mental",
        "implications": ["reduced_focus", "emotional_vulnerability"],
    },
    r"sospettoso|sospettosa|diffidente|paranoico|paranoica|guardingo|guardinga|circospetto|circospetta|non si fida|non si fidano|insospettito|insospettita|dubbioso|dubbiosa": {
        "state_key": "suspicious",
        "category": "mental",
        "implications": ["distrusts_others", "hypervigilant"],
    },
    r"triste|depresso|depressa|melanconico|malinconica|cupo|cupa|mesto|mesta|tetro|tetra|malinconico|malinconica|giù di morale|abbacchiato|abbacchiata|amareggiato|amareggiata": {
        "state_key": "sad",
        "category": "mental",
        "implications": ["reduced_motivation", "emotional_vulnerability"],
    },
    r"umiliato|umiliata|svergognato|svergognata|mortificato|mortificata|avvilito|avvilita|ridicolizzato|ridicolizzata|disonorato|disonorata": {
        "state_key": "humiliated",
        "category": "mental",
        "implications": ["reduced_morale", "desire_for_revenge"],
    },
    r"nostalgico|nostalgica|pieno di nostalgia|piena di nostalgia|rimpiange|sente la mancanza": {
        "state_key": "nostalgic",
        "category": "mental",
        "implications": ["reduced_focus", "emotional_vulnerability"],
    },
    r"geloso|gelosa|invidioso|invidiosa|pieno di invidia|piena di invidia|roso dalla gelosia|rosa dalla gelosia": {
        "state_key": "jealous",
        "category": "mental",
        "implications": ["hostility_toward_rival", "irrational_behavior"],
    },

    # Mental - positive
    r"determinato|determinata|risoluto|risoluta|deciso|decisa|inflessibile|irremovibile|incrollabile|fermo|ferma|ostinato|ostinata|tenace|caparbio|caparbia": {
        "state_key": "determined",
        "category": "mental",
        "implications": ["increased_willpower", "hard_to_dissuade"],
    },
    r"coraggioso|coraggiosa|impavido|impavida|valoroso|valorosa|audace|intrepido|intrepida|temerario|temeraria|ardimentoso|ardimentosa|eroico|eroica|prode|senza paura": {
        "state_key": "brave",
        "category": "mental",
        "implications": ["resistance_to_fear", "inspires_others"],
    },
    r"calmo|calma|sereno|serena|tranquillo|tranquilla|pacato|pacata|imperturbabile|placido|placida|disteso|distesa|rilassato|rilassata|in pace": {
        "state_key": "calm",
        "category": "mental",
        "implications": ["clear_judgment", "steady_actions"],
    },
    r"felice|contento|contenta|gioioso|gioiosa|allegro|allegra|raggiante|euforico|euforica|entusiasta|esultante|soddisfatto|soddisfatta|appagato|appagata": {
        "state_key": "happy",
        "category": "mental",
        "implications": ["increased_morale", "cooperative"],
    },
    r"speranzoso|speranzosa|fiducioso|fiduciosa|ottimista|pieno di speranza|piena di speranza": {
        "state_key": "hopeful",
        "category": "mental",
        "implications": ["increased_morale", "perseverance"],
    },

    # Social
    r"tradito|tradita|pugnalato alle spalle|pugnalata alle spalle|ingannato|ingannata|raggirato|raggirata|fregato|fregata|preso in giro|presa in giro": {
        "state_key": "betrayed",
        "category": "social",
        "implications": ["distrusts_betrayer", "emotional_damage"],
    },
    r"esiliato|esiliata|bandito|bandita|cacciato|cacciata|espulso|espulsa|scacciato|scacciata|messo al bando|messa al bando|allontanato|allontanata|estromesso|estromessa|ostracizzato|ostracizzata": {
        "state_key": "exiled",
        "category": "social",
        "implications": ["cannot_return", "alone"],
    },
    r"rispettato|rispettata|ammirato|ammirata|venerato|venerata|stimato|stimata|onorato|onorata|riverito|riverita|acclamato|acclamata|osannato|osannata|apprezzato|apprezzata": {
        "state_key": "respected",
        "category": "social",
        "implications": ["influence_over_others", "leadership"],
    },
    r"odiato|odiata|disprezzato|disprezzata|temuto|temuta|detestato|detestata|aborrito|aborrita|inviso|invisa|malvisto|malvista|impopolare": {
        "state_key": "feared",
        "category": "social",
        "implications": ["intimidation", "isolation"],
    },
    r"indebitato|indebitata|in debito|deve un favore|ha un debito|pieno di debiti|piena di debiti": {
        "state_key": "indebted",
        "category": "social",
        "implications": ["owes_favor", "can_be_leveraged"],
    },
    r"solo|sola|isolato|isolata|abbandonato da tutti|abbandonata da tutti|solitario|solitaria|emarginato|emarginata|tagliato fuori|tagliata fuori|senza alleati|senza amici": {
        "state_key": "alone",
        "category": "social",
        "implications": ["no_support", "vulnerable"],
    },
    r"leader|capo|capogruppo|guida del gruppo|a capo di|al comando|comanda il gruppo|dirige il gruppo|è il leader|è la leader|diventa leader|eletto leader|eletta leader|scelto come leader|scelta come leader": {
        "state_key": "leader",
        "category": "social",
        "implications": ["authority", "responsibility", "target"],
    },

    # Possession
    r"derubato|derubata|svaligiato|svaligiata|privato di tutto|priva di tutto|saccheggiato|saccheggiata|spogliato|spogliata|defraudato|defraudata": {
        "state_key": "robbed",
        "category": "possession",
        "implications": ["lost_possessions", "vulnerable"],
    },
    r"ricco|ricca|benestante|facoltoso|facoltosa|abbiente|agiato|agiata|danaroso|danarosa|pieno di risorse|piena di risorse": {
        "state_key": "wealthy",
        "category": "possession",
        "implications": ["has_resources", "target_for_theft"],
    },

    # Environmental
    r"al buio|nell'oscurit[aà]|buio pesto|tenebre|nel buio|immerso nel buio|immersa nel buio|nell'ombra|nelle tenebre|senza luce": {
        "state_key": "in_darkness",
        "category": "environmental",
        "implications": ["reduced_visibility", "cannot_see"],
    },
    r"sotto la pioggia|piove|diluvio|temporale|tempesta|uragano|tifone|bufera|pioggia torrenziale|pioggia battente|acquazzone|nubifragio|tornado": {
        "state_key": "storming",
        "category": "environmental",
        "implications": ["reduced_visibility", "difficult_travel"],
    },
    r"nevica|sotto la neve|ghiacciato|ghiacciata|gelato|gelata|congelato|congelata|sotto zero|gelo|gelido|gelida|freddissimo|freddissima|intirizzito|intirizzita|assiderato|assiderata|coperto di neve|coperta di neve|coperto di ghiaccio|coperta di ghiaccio": {
        "state_key": "frozen",
        "category": "environmental",
        "implications": ["hypothermia_risk", "slippery", "reduced_mobility"],
    },
    r"al sicuro|in salvo|protetto|protetta|al riparo|fuori pericolo|in un posto sicuro|in un luogo sicuro|è salvo|è salva": {
        "state_key": "safe",
        "category": "environmental",
        "implications": ["can_rest", "no_immediate_threat"],
    },
    r"in pericolo|minacciato|minacciata|a rischio|in grave pericolo|in pericolo di vita|rischia la vita|rischia di morire|non è al sicuro|non è in salvo": {
        "state_key": "endangered",
        "category": "environmental",
        "implications": ["needs_escape", "time_pressure"],
    },

    # Knowledge
    r"ignaro|ignara|inconsapevole|non sa|non sanno|non sospetta|non si rende conto|non immagina|non immaginano|all'oscuro|all'oscuro di tutto": {
        "state_key": "unaware",
        "category": "knowledge",
        "implications": ["can_be_surprised", "vulnerable_to_deception"],
    },
    r"informato|informata|al corrente|consapevole|sa tutto|sa bene|è a conoscenza|è a conoscenza di|ben informato|ben informata|aggiornato|aggiornata": {
        "state_key": "informed",
        "category": "knowledge",
        "implications": ["cannot_be_deceived_easily", "strategic_advantage"],
    },
    r"ingannato|ingannata|raggirato|raggirata|manipolato|manipolata|fuorviato|fuorviata|depistato|depistata|tratto in inganno|tratta in inganno": {
        "state_key": "deceived",
        "category": "knowledge",
        "implications": ["acting_on_false_info", "vulnerable"],
    },
}


# ==============================================================================
# Relationship patterns - italian
# ==============================================================================

RELATIONSHIP_PATTERNS: dict[str, str] = {
    # Location
    r"(?:si trova|entra|arriva|cammina verso|raggiunge|si rifugia|si nasconde|giunge|si reca|va|approda|atterra|sbarca|penetra|irrompe|fa irruzione)\s+(?:a|al|alla|all'|allo|ai|nel|nella|nell'|nello|nei|nelle|in|dentro|presso|verso)\s+": "LOCATED_AT",
    r"(?:vive|abita|risiede|dimora|alloggia|si stabilisce|si installa|ha la base|ha il rifugio)\s+(?:a|al|alla|all'|allo|nel|nella|nell'|nello|in|presso|nei pressi di)\s+": "LIVES_AT",

    # Possession
    r"(?:possiede|tiene|porta|impugna|brandisce|afferra|prende|raccoglie|recupera|ha in mano|stringe|tiene in mano|ha con sé|ha con s[eé]|si procura|ottiene)\s+": "CARRIES",
    r"(?:trova|rinviene|scopre|recupera)\s+(?:un|una|uno|l'|la|il|lo|le|i|gli)\s+": "FINDS",
    r"(?:indossa|veste|ha addosso|porta addosso|si mette|sfoggia)\s+": "WEARS",

    # Alliance/Friendship
    r"(?:alleato|alleata|amico|amica|compagno|compagna|complice|sodale|camerata|socio|socia)\s+di\s+": "ALLIED_TO",
    r"(?:si allea|stringe un patto|fa un accordo|fa un'alleanza|si accorda|collabora|coopera|si associa|fa squadra|unisce le forze)\s+(?:con|insieme a)\s+": "ALLIED_TO",
    r"(?:insieme|assieme)\s+(?:a|ad|con)\s+": "ALLIED_TO",
    r"(?:incontra|rivede|si imbatte|si imbatte in)\s+": "MEETS",

    # Hostility
    r"(?:nemico|nemica|ostile|avversario|avversaria|rivale|antagonista)\s+di\s+": "HOSTILE_TO",
    r"(?:odia|detesta|disprezza|combatte contro|lotta contro|è in guerra con|ha in odio|non sopporta|è avversario di|è avversaria di|è nemico di|è nemica di)\s+": "HOSTILE_TO",
    r"(?:si scontra|si batte|duella|litiga|discute animatamente)\s+con\s+": "HOSTILE_TO",

    # Membership
    r"(?:membro|parte|appartenente|affiliato|affiliata|componente|rappresentante)\s+(?:di|del|della|dei|delle|dello|dell')\s+": "MEMBER_OF",
    r"(?:si unisce|entra a far parte|aderisce|entra nel|entra nella|entra nell'|fa parte)\s+(?:a|al|alla|all'|del|della|dell'|dei|delle)\s+": "MEMBER_OF",
    r"(?:appartiene|fa parte)\s+(?:a|al|alla|all'|del|della|dell'|dei|delle)\s+": "MEMBER_OF",

    # Family
    r"(?:figlio|figlia|figliolo|figliola)\s+di\s+": "CHILD_OF",
    r"(?:padre|madre|genitore|papà|mamma|babbo)\s+di\s+": "PARENT_OF",
    r"(?:fratello|sorella|fratellastro|sorellastra|gemello|gemella)\s+di\s+": "SIBLING_OF",
    r"(?:marito|moglie|sposo|sposa|consorte|compagno|compagna|fidanzato|fidanzata|amante)\s+di\s+": "MARRIED_TO",
    r"(?:nipote|nonno|nonna|zio|zia|cugino|cugina|suocero|suocera|genero|nuora|cognato|cognata)\s+di\s+": "RELATIVE_OF",
    r"(?:sua moglie|suo marito|la sua compagna|il suo compagno)\s+": "MARRIED_TO",
    r"(?:suo figlio|sua figlia|il suo bambino|la sua bambina)\s+": "PARENT_OF",
    r"(?:suo padre|sua madre|il suo papà|la sua mamma)\s+": "CHILD_OF",
    r"(?:suo fratello|sua sorella)\s+": "SIBLING_OF",

    # Protection/Following
    r"(?:protegge|difende|sorveglia|fa la guardia|veglia su|tiene al sicuro|mette in salvo|scherma|copre le spalle)\s+": "PROTECTS",
    r"(?:segue|accompagna|scorta|affianca|tallona|è al fianco di|resta con|rimane con|va con|viaggia con|cammina con)\s+": "FOLLOWS",

    # Leadership
    r"(?:comanda|guida|capeggia|governa|dirige|conduce|è a capo di|è il leader di|è la leader di|prende il comando|assume il comando)\s+": "LEADS",
    r"(?:obbedisce|risponde|serve|è al servizio|è fedele|è devoto|è devota|è sottomesso|è sottomessa|lavora per|milita per)\s+(?:a|di|per)\s+": "SERVES",

    # Trust/Distrust
    r"(?:si fida|ha fiducia|si affida|conta su|fa affidamento su)\s+(?:di|in|su)\s+": "TRUSTS",
    r"(?:non si fida|diffida|sospetta|non ha fiducia|nutre dubbi su|ha dei sospetti su)\s+(?:di|su)\s+": "DISTRUSTS",

    # Teaching/Learning
    r"(?:insegna|addestra|istruisce|educa|forma|allena|prepara)\s+": "TEACHES",
    r"(?:impara da|è allievo di|è allieva di|è l'apprendista di|studia con)\s+": "LEARNS_FROM",

    # Rescue/Save
    r"(?:salva|libera|soccorre|riscatta|tira fuori|mette in salvo|strappa alla morte|strappa da)\s+": "SAVES",

    # Communication
    r"(?:parla con|dice a|racconta a|confessa a|rivela a|avverte|avvisa|informa|comunica con|si confida con)\s+": "TALKS_TO",
}


# ==============================================================================
# Verb → relationship mapping - italian
# ==============================================================================

VERB_TO_RELATIONSHIP: dict[str, str] = {
    # Hostility / Combat
    "attaccare": "HOSTILE_TO", "combattere": "HOSTILE_TO", "odiare": "HOSTILE_TO",
    "aggredire": "HOSTILE_TO", "assalire": "HOSTILE_TO", "minacciare": "HOSTILE_TO",
    "sfidare": "HOSTILE_TO", "provocare": "HOSTILE_TO", "avversare": "HOSTILE_TO",
    "contrastare": "HOSTILE_TO", "opporsi": "HOSTILE_TO", "ostacolare": "HOSTILE_TO",
    "affrontare": "HOSTILE_TO", "scontrarsi": "HOSTILE_TO",

    # Alliance / Help
    "aiutare": "ALLIED_TO", "soccorrere": "ALLIED_TO", "assistere": "ALLIED_TO",
    "collaborare": "ALLIED_TO", "cooperare": "ALLIED_TO", "allearsi": "ALLIED_TO",
    "affiancare": "ALLIED_TO", "sostenere": "ALLIED_TO", "appoggiare": "ALLIED_TO",
    "supportare": "ALLIED_TO",

    # Protection
    "proteggere": "PROTECTS", "difendere": "PROTECTS", "scudare": "PROTECTS",
    "sorvegliare": "PROTECTS", "vegliare": "PROTECTS", "custodire": "PROTECTS",
    "scortare": "PROTECTS", "coprire": "PROTECTS",

    # Following / Accompanying
    "seguire": "FOLLOWS", "accompagnare": "FOLLOWS",
    "pedinare": "FOLLOWS", "inseguire": "FOLLOWS", "tallonare": "FOLLOWS",
    "affiancare": "FOLLOWS",

    # Love / Marriage
    "amare": "LOVES", "sposare": "MARRIED_TO", "fidanzarsi": "MARRIED_TO",

    # Possession
    "possedere": "OWNS", "portare": "CARRIES", "impugnare": "CARRIES",
    "brandire": "CARRIES", "raccogliere": "CARRIES", "prendere": "CARRIES",
    "afferrare": "CARRIES", "stringere": "CARRIES", "tenere": "CARRIES",
    "trovare": "FINDS", "recuperare": "FINDS", "rinvenire": "FINDS",

    # Meeting
    "incontrare": "MEETS", "imbattersi": "MEETS", "rivedere": "MEETS",
    "raggiungere": "MEETS", "riunirsi": "MEETS",

    # Leadership
    "guidare": "LEADS", "comandare": "LEADS", "governare": "LEADS",
    "capeggiare": "LEADS", "dirigere": "LEADS", "condurre": "LEADS",

    # Betrayal / Deception
    "tradire": "BETRAYED", "ingannare": "DECEIVES", "mentire": "DECEIVES",
    "manipolare": "DECEIVES", "raggirare": "DECEIVES", "imbrogliare": "DECEIVES",
    "fregare": "DECEIVES", "truffare": "DECEIVES",

    # Violence / Kill
    "uccidere": "KILLED", "ammazzare": "KILLED", "assassinare": "KILLED",
    "eliminare": "KILLED", "giustiziare": "KILLED", "massacrare": "KILLED",
    "sterminare": "KILLED", "trucidare": "KILLED", "decapitare": "KILLED",
    "sgozzare": "KILLED", "abbattere": "KILLED",

    # Wound
    "ferire": "WOUNDED", "colpire": "WOUNDED", "pugnalare": "WOUNDED",
    "sparare": "WOUNDED", "tagliare": "WOUNDED", "graffiare": "WOUNDED",
    "mordere": "WOUNDED", "azzannare": "WOUNDED", "trafiggere": "WOUNDED",
    "percuotere": "WOUNDED", "picchiare": "WOUNDED", "pestare": "WOUNDED",

    # Rescue / Save
    "salvare": "SAVED", "liberare": "SAVED", "riscattare": "SAVED",
    "soccorrere": "SAVED", "strappare": "SAVED",

    # Teaching / Learning
    "insegnare": "TEACHES", "addestrare": "TEACHES", "istruire": "TEACHES",
    "allenare": "TEACHES", "formare": "TEACHES", "educare": "TEACHES",

    # Capture
    "catturare": "CAPTURED", "imprigionare": "CAPTURED", "rapire": "CAPTURED",
    "sequestrare": "CAPTURED", "rinchiudere": "CAPTURED", "arrestare": "CAPTURED",
    "intrappolare": "CAPTURED",

    # Communication
    "dire": "TALKS_TO", "parlare": "TALKS_TO", "chiedere": "TALKS_TO",
    "rispondere": "TALKS_TO", "raccontare": "TALKS_TO", "confessare": "TALKS_TO",
    "rivelare": "TALKS_TO", "avvertire": "TALKS_TO", "informare": "TALKS_TO",
    "ordinare": "TALKS_TO", "supplicare": "TALKS_TO", "implorare": "TALKS_TO",
    "gridare": "TALKS_TO", "sussurrare": "TALKS_TO",

    # Abandonment
    "abbandonare": "ABANDONED", "lasciare": "ABANDONED", "piantare": "ABANDONED",

    # Obedience
    "obbedire": "SERVES", "servire": "SERVES", "sottomettersi": "SERVES",
}


# ==============================================================================
# Event patterns - italian
# ==============================================================================

EVENT_PATTERNS: dict[str, str] = {
    # Combat
    r"\b(?:combatte|combattono|attacca|attaccano|colpisce|colpiscono|spara|sparano|uccide|uccidono|ferisce|feriscono|pugna|pugnano|aggredisce|aggrediscono|assale|assalgono|pugnala|pugnalano|trafigge|trafiggono|decapita|decapitano|massacra|massacrano|stermina|sterminano|sgozza|sgozzano|abbatte|abbattono|si scontra|si scontrano|si batte|si battono|duella|duellano)\b": "combat",
    r"\b(?:prende a pugni|colpisce con|sferra un colpo|sferra un fendente|combatte contro|lotta contro|lottano)\b": "combat",
    
    # Discovery
    r"\b(?:scopre|scoprono|trova|trovano|nota|notano|osserva|osservano|avvista|avvistano|individua|individuano|scorge|scorgono|riconosce|riconoscono|intravede|intravedono|rinviene|rinvengono)\b": "discovery",
    r"\b(?:si accorge|si accorgono|si imbatte|si imbattono|incontra|incontrano|rivede|rivedono)\b": "discovery",
    
    # Dialogue
    r"\b(?:dice|dicono|chiede|chiedono|risponde|rispondono|grida|gridano|sussurra|sussurrano|parla|parlano|racconta|raccontano|confessa|confessano|rivela|rivelano|supplica|supplicano|implora|implorano|ordina|ordinano|annuncia|annunciano|avverte|avvertono|minaccia|minacciano)\b": "dialogue",
    r"\b(?:mormora|mormorano|bisbiglia|bisbigliano|urla|urlano|esclama|esclamano|dichiara|dichiarano|propone|propongono|suggerisce|suggeriscono|spiega|spiegano|ammette|ammettono|nega|negano|promette|promettono|giura|giurano)\b": "dialogue",
    
    # Travel / Movement
    r"\b(?:cammina|camminano|corre|corrono|fugge|fuggono|viaggia|viaggiano|cavalca|cavalcano|parte|partono|arriva|arrivano|scappa|scappano)\b": "travel",
    r"\b(?:si dirige|si dirigono|si allontana|si allontanano|si avvicina|si avvicinano|si muove|si muovono|si sposta|si spostano|si ritira|si ritirano|si rifugia|si rifugiano)\b": "travel",
    r"\b(?:attraversa|attraversano|percorre|percorrono|raggiunge|raggiungono|migra|migrano|striscia|strisciano|nuota|nuotano|scala|scalano)\b": "travel",
    r"\b(?:sale|salgono|scende|scendono|entra|entrano|esce|escono)\b": "travel",
    r"\b(?:si arrampica|si arrampicano|precipita|precipitano|si tuffa|si tuffano|si lancia|si lanciano)\b": "travel",
    
    # Death
    r"\b(?:muore|muoiono|perisce|periscono|soccombe|soccombono|spira|spirano|si spegne|si spengono)\b": "death",
    r"\b(?:cade morto|cade morta|cadono morti|perde la vita|perdono la vita|cessa di vivere|non respira più|tirare le cuoia)\b": "death",
    r"\b(?:viene ucciso|viene uccisa|vengono uccisi|esala l'ultimo respiro)\b": "death",
    
    # Construction / Repair
    r"\b(?:costruisce|costruiscono|ripara|riparano|crea|creano|assembla|assemblano|edifica|edificano|erige|erigono|fortifica|fortificano|barrica|barricano|fabbrica|fabbricano|innalza|innalzano|sistema|sistemano|aggiusta|aggiustano|ricostruisce|ricostruiscono)\b": "construction",
    
    # Interaction with objects
    r"\b(?:apre|aprono|chiude|chiudono|sblocca|sbloccano|rompe|rompono|forza|forzano|attiva|attivano|disattiva|disattivano|accende|accendono|spegne|spengono|lancia|lanciano|getta|gettano|distrugge|distruggono|demolisce|demoliscono|frantuma|frantumano|spacca|spaccano|sfonda|sfondano)\b": "interaction",
    
    # Social events
    r"\b(?:si allea|si alleano|si unisce|si uniscono|si accorda|si accordano|si allea con|si alleano con)\b": "social",
    r"\b(?:stringe un patto|stringono un patto|tradisce|tradiscono|abbandona|abbandonano|esilia|esiliano|bandisce|bandiscono|negozia|negoziano|tratta|trattano|fa pace|fanno pace|dichiara guerra|dichiarano guerra)\b": "social",
    
    # Emotional events
    r"\b(?:piange|piangono|ride|ridono|abbraccia|abbracciano|bacia|baciano|si dispera|si disperano|prega|pregano|singhiozza|singhiozzano|si commuove|si commuovono|esulta|esultano|festeggia|festeggiano)\b": "emotional",
    r"\b(?:si arrabbia|si arrabbiano|si infuria|si infuriano|scoppia a piangere|scoppia a ridere|crolla a terra|si inginocchia)\b": "emotional",
    
    # Stealth
    r"\b(?:si nasconde|si nascondono|si intrufola|si intrufolano|spia|spiano|origlia|origliano|ruba|rubano|deruba|derubano|sottrae|sottraggono|si infiltra|si infiltrano|sgattaiola|sgattaiolano)\b": "stealth",
    r"\b(?:furtivamente|di nascosto|di soppiatto|in segreto)\b": "stealth",
    
    # Awakening / Consciousness
    r"\b(?:si risveglia|si risvegliano|si sveglia|si svegliano|riprende conoscenza|riprendono conoscenza|apre gli occhi|torna in sé|rinviene|rinvengono|si rialza|si rialzano)\b": "awakening",
    
    # Transformation / Change
    r"\b(?:diventa|diventano|si trasforma|si trasformano|muta|mutano|evolve|evolvono|cambia|cambiano|cresce|crescono|invecchia|invecchiano|perde|perdono|acquisisce|acquisiscono|impara|imparano|dimentica|dimenticano)\b": "transformation",
}


# ==============================================================================
# Knowledge patterns - italian
# ==============================================================================

KNOW_PATTERNS: list[tuple[str, str]] = [
    (r"(?:sa|sapeva|scopre|scoprì|apprende|capisce|comprende|viene a sapere|realizza|si rende conto|si accorge|intuisce|deduce|capì|comprese|apprese|scoprì|ha scoperto|ha capito|ha compreso|ha appreso)\s+(?:che|di|del|della|dell'|dello|dei|delle)", "knows_about"),
    (r"(?:sospetta|dubita|teme|intuisce|fiuta|ha il sospetto|ha il presentimento|non si fida|presagisce|paventa)\s+(?:che|di|del|della)", "suspects"),
    (r"(?:vede|osserva|assiste|testimonia|è testimone|nota con i propri occhi|ha visto|ha osservato|fu testimone|ha assistito|scorge|avvista)", "witnessed"),
    (r"(?:non sa|ignora|è ignaro|è ignara|non sospetta|non immagina|non si rende conto|non ha idea|non si accorge|non capisce|non comprende)", "unaware_of"),
    (r"(?:crede|è convinto|è convinta|pensa|ritiene|suppone|presume|è persuaso|è persuasa|si convince|è certo|è certa)\s+(?:che|di|del|della)", "believes"),
    (r"(?:ricorda|rammenta|si ricorda|ha memoria|non dimentica|non ha dimenticato|gli torna in mente|le torna in mente|ripensa|rievoca)\s+(?:di|che|del|della|dell'|quando|come)", "remembers"),
    (r"(?:mente|inganna|nasconde la verità|finge|dissimula|omette|tace|non dice la verità|racconta bugie|dice il falso)\s+(?:a|con|su|riguardo|circa|quando)", "lies_about"),
    (r"(?:confessa|ammette|rivela|svela|confida|dichiara)\s+(?:che|di|a|del|della)", "reveals"),
    (r"(?:promette|giura|garantisce|assicura|si impegna)\s+(?:che|di|a)", "promises"),
    (r"(?:decide|sceglie|opta|determina|stabilisce)\s+(?:di|che|per)", "decides"),
]


# ==============================================================================
# Utilities
# ==============================================================================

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
    "leader": 0.6,
    "alone": 0.6,
}


PRONOUNS_3P: set[str] = {"lui", "lei", "egli", "ella", "esso", "essa", "lo", "la", "gli", "le"}

PASSIVE_AGENT_LEMMAS: set[str] = {"da", "dal", "dalla", "dai", "dalle", "degli", "dello"}

ENTITY_LABELS: set[str] = {"PER", "LOC", "ORG", "FAC"}

PERSON_LABELS: set[str] = {"PER"}

KNOWLEDGE_HOLDER_LABELS: set[str] = {"PER", "ORG"}

KNOWLEDGE_SUBJECT_LABELS: set[str] = {"PER", "LOC", "ORG"}

SUBJECT_DEPS: tuple[str, ...] = ("nsubj", "nsubj:pass")

OBJECT_DEPS: tuple[str, ...] = ("obj", "dobj", "iobj")

VERB_CLAUSE_DEPS: set[str] = {"ROOT", "xcomp", "ccomp", "advcl", "conj", "relcl"}

ACTION_LEMMAS: set[str] = {
    "attaccare", "combattere", "uccidere", "fuggire", "correre",
    "sparare", "colpire", "pugnalare", "esplodere", "crollare",
    "aggredire", "assalire", "ferire",
}

TEMPORAL_LEMMAS: set[str] = {
    "anno", "giorno", "mese", "secolo", "epoca", "era", "prima", "dopo", "durante",
}

DESCRIPTION_VERB_LEMMAS: set[str] = {
    "essere", "sembrare", "apparire", "diventare", "restare", "rimanere",
}

FACT_MIN_LENGTH: int = 20

FACT_MAX_LENGTH: int = 300

FACT_MIN_SCORE: int = 2

FACT_MAX_RESULTS: int = 15
