from app.core.config import settings
from app.core.logger import logger
from app.model.extraction_response import ExtractionResponse, ExtractedEntity, ExtractedStateChange, ExtractedRelationship, ExtractedEvent, ExtractedKnowledge
from spacy.language import Language
from spacy.tokens import Doc, Span, Token
from spacy.matcher import PhraseMatcher
from app.agent.constants import (
    SPACY_LABEL_MAP, STATE_PATTERNS, RELATIONSHIP_PATTERNS,
    VERB_TO_RELATIONSHIP, EVENT_PATTERNS, KNOW_PATTERNS,
    PROPN_STOPWORDS, NEGATION_LEMMAS,
    SEVERITY_BY_CATEGORY, SEVERITY_OVERRIDES,
)
import spacy
import time
import re


class ExtractorAgent:

    def __init__(self, model: str):
        self._nlp: Language | None = None

        # SpaCy model load
        self._nlp = spacy.load(model)
        logger.info(f"SpaCy model loaded ({model})")


    # Extraction pipeline
    # spaCy → entities → dedup → parsing → relationship/events → pattern matching → state changes, facts
    def extract(self, text: str, known_entity_names: list[str] | None = None, language: str = "it") -> ExtractionResponse:
        logger.debug(f"Incoming text: {text}")
        logger.info("Extraction started")
        t0 = time.perf_counter()
        known_original = set(known_entity_names or [])
        known = {n.lower() for n in known_original}

        doc = self._nlp(text)

        # Build phrase matcher for known entity names (efficient token-aligned matching)
        phrase_matcher = self._build_phrase_matcher(known_original) if known_original else None

        raw_entities = self._extract_entities(doc, known, phrase_matcher)
        entities, alias_map = self._deduplicate_entities(raw_entities, known_original)
        all_names = {n.lower() for n in known_original} | {e.name.lower() for e in entities}
        state_changes = self._extract_states(doc, all_names, alias_map)
        relationships = self._extract_relationships(doc, all_names, alias_map)
        events = self._extract_events(doc, all_names, alias_map)
        knowledge = self._extract_knowledge(doc, all_names, alias_map)
        facts = self._extract_facts(doc)
        elapsed = (time.perf_counter() - t0) * 1000
        processing_time = round(elapsed, 2)

        logger.info(f"Extraction completed in {processing_time}ms")

        return ExtractionResponse(
            entities=entities,
            state_changes=state_changes,
            relationships=relationships,
            events=events,
            knowledge_updates=knowledge,
            facts=facts,
            language=language,
            sentences_analyzed=len(list(doc.sents)),
            processing_time_ms=processing_time,
        )


    # ==========================================================================
    # Foundation helpers
    # ==========================================================================

    def _build_phrase_matcher(self, names: set[str]) -> PhraseMatcher:
        matcher = PhraseMatcher(self._nlp.vocab, attr="LOWER")
        patterns = [self._nlp.make_doc(name) for name in names if name.strip()]
        if patterns:
            matcher.add("KNOWN_ENTITIES", patterns)
        return matcher

    @staticmethod
    def _is_negated(token: Token) -> bool:
        # Direct negation modifiers on the token
        for child in token.children:
            if child.dep_ == "advmod" and child.lemma_ in NEGATION_LEMMAS:
                return True
        # If token is an adjective/complement, check negation on the governing verb
        if token.dep_ in ("amod", "acomp", "attr", "conj") and token.head.pos_ in ("VERB", "AUX"):
            for child in token.head.children:
                if child.dep_ == "advmod" and child.lemma_ in NEGATION_LEMMAS:
                    return True
        # Check the AUX path for Italian "non è ferito"
        if token.head.pos_ == "AUX":
            for child in token.head.children:
                if child.dep_ == "advmod" and child.lemma_ in NEGATION_LEMMAS:
                    return True
        return False

    def _find_subject_of_token(self, token: Token, all_names: set[str]) -> str | None:
        # If token is a predicate adjective, its subject is on the cop/head verb
        head = token.head
        if head.pos_ in ("AUX", "VERB"):
            for child in head.children:
                if child.dep_ in ("nsubj", "nsubj:pass"):
                    name = self._resolve_entity_name(child, all_names)
                    if name:
                        return name
        # If token is ROOT or a verb
        if token.dep_ == "ROOT" or token.pos_ == "VERB":
            for child in token.children:
                if child.dep_ in ("nsubj", "nsubj:pass"):
                    name = self._resolve_entity_name(child, all_names)
                    if name:
                        return name
        return None


    # ==========================================================================
    # Entity deduplication
    # ==========================================================================

    # Merge entities that are short forms of each other and returns deduplicated list and alias_map: {short_lower: canonical_name}
    def _deduplicate_entities(self, entities: list[ExtractedEntity], known: set[str]) -> tuple[list[ExtractedEntity], dict[str, str]]:
        alias_map: dict[str, str] = {}

        # Resolve against known names (from memory service)
        surviving: list[ExtractedEntity] = []
        for ent in entities:
            canonical = self._find_canonical_name(ent.name, known)
            if canonical:
                alias_map[ent.name.lower()] = canonical
                alias_map[canonical.lower()] = canonical
                logger.debug(f"Deduplicate: '{ent.name}' -> known '{canonical}'")
            else:
                surviving.append(ent)

        # Resolve within the batch (short form → longest form) and sort by name length descending so longest names come first
        surviving.sort(key=lambda e: len(e.name), reverse=True)

        deduplicated: list[ExtractedEntity] = []
        canonical_names: list[str] = []

        for ent in surviving:
            match = self._find_canonical_name(ent.name, set(canonical_names))
            if match:
                alias_map[ent.name.lower()] = match
                alias_map[match.lower()] = match

                # Merge description if the short form has unique info
                for existing in deduplicated:
                    if existing.name.lower() == match.lower():
                        existing.description = self._merge_descriptions(existing.description, ent.description)
                        break
                logger.debug(f"Deduplicate: '{ent.name}' -> '{match}'")
            else:
                deduplicated.append(ent)
                canonical_names.append(ent.name)

        return deduplicated, alias_map


    # Check if name is a short form of any candidate
    def _find_canonical_name(self, name: str, candidates: set[str]) -> str | None:
        name_lower = name.lower()
        name_parts = name_lower.split()

        for candidate in candidates:
            candidate_str = (candidate if isinstance(candidate, str) else str(candidate)).lower()
            candidate_parts = candidate_str.split()

            # Exact match
            if name_lower == candidate_str:
                return self._original_case(candidate_str, candidates)

            # Name is a token inside candidate ("Rick" in "Rick Grimes")
            if name_lower in candidate_parts:
                return self._original_case(candidate, candidates)

            # Candidate is a token inside name ("Rick" in "Rick Grimes")
            if candidate_str in name_parts:
                return name

            # Share first/last token
            if self._shares_edge_short_long(name_parts, candidate_parts):
                if len(name) >= len(candidate_str):
                    return name
                return self._original_case(candidate, candidates)

        return None

    def _shares_edge(self, name_parts, candidate_parts) -> bool:
        return (
            bool(name_parts)
            and bool(candidate_parts)
            and (name_parts[0] == candidate_parts[0] or name_parts[-1] == candidate_parts[-1])
        )

    # Only consider edge-sharing when comparing short-form (1 token) to long-form (>=2 tokens)
    def _shares_edge_short_long(self, name_parts: list[str], candidate_parts: list[str]) -> bool:
        if len(name_parts) == 1 and len(candidate_parts) >= 2:
            return name_parts[0] == candidate_parts[0] or name_parts[0] == candidate_parts[-1]

        if len(candidate_parts) == 1 and len(name_parts) >= 2:
            return candidate_parts[0] == name_parts[0] or candidate_parts[0] == name_parts[-1]

        return False


    # Recover original casing from candidates set
    @staticmethod
    def _original_case(name_lower: str, candidates: set[str]) -> str:
        for c in candidates:
            if c.lower() == name_lower.lower():
                return c
        return name_lower


    # Append new description if it adds info
    @staticmethod
    def _merge_descriptions(existing: str, new: str) -> str:
        if not new or new in existing:
            return existing
        if existing in new:
            return new
        return f"{existing} {new}"


    # Resolve a name through the alias map
    def _resolve_name(self, name: str, alias_map: dict[str, str]) -> str:
        return alias_map.get(name.lower(), name)


    # ==========================================================================
    # Entities
    # ==========================================================================

    # Extract entities from processed document
    def _extract_entities(self, doc: Doc, known: set[str], phrase_matcher: PhraseMatcher | None = None) -> list[ExtractedEntity]:
        entities: list[ExtractedEntity] = []
        seen: set[str] = set()

        # Pass 1: spaCy NER entities
        for ent in doc.ents:
            name = ent.text.strip()
            name_lower = name.lower()

            # Skip known and duplicates
            if name_lower in known or name_lower in seen:
                continue
            if len(name) < 2:
                continue

            entity_type = SPACY_LABEL_MAP.get(ent.label_, "")
            if not entity_type:
                continue

            # Build description from surrounding context
            sent = ent.sent
            description = self._build_entity_description(name, sent, doc)

            entities.append(ExtractedEntity(
                name=name,
                entity_type=entity_type,
                description=description,
                confidence=1.0,
                spacy_label=ent.label_,
                start_char=ent.start_char,
                end_char=ent.end_char,
            ))

            logger.debug(f"Found entity via NER (name: {name}, type: {entity_type})")
            seen.add(name_lower)

        # Pass 2: PROPN fallback for fictional names missed by NER
        i = 0
        while i < len(doc):
            token = doc[i]
            if token.pos_ == "PROPN" and token.ent_type_ == "":
                # Collect consecutive PROPN tokens without entity type
                name_tokens = [token]
                j = i + 1
                while j < len(doc) and doc[j].pos_ == "PROPN" and doc[j].ent_type_ == "":
                    name_tokens.append(doc[j])
                    j += 1

                name = " ".join(t.text for t in name_tokens)
                name_lower = name.lower()

                if (name_lower not in seen
                    and name_lower not in known
                    and len(name) >= 2
                    and name_lower not in PROPN_STOPWORDS):

                    sent = token.sent
                    description = self._build_entity_description(name, sent, doc)

                    entities.append(ExtractedEntity(
                        name=name,
                        entity_type="character",
                        description=description,
                        confidence=0.7,
                        spacy_label="PROPN_HEURISTIC",
                        start_char=name_tokens[0].idx,
                        end_char=name_tokens[-1].idx + len(name_tokens[-1].text),
                    ))

                    logger.debug(f"Found entity via PROPN heuristic (name: {name})")
                    seen.add(name_lower)

                i = j
            else:
                i += 1

        return entities


    # Extract a description from the sentence containing the entity
    def _build_entity_description(self, name: str, sent: Span, _doc: Doc) -> str:
        text = sent.text.strip()
        if len(text) < 200:
            return text

        idx = text.lower().find(name.lower())
        if idx >= 0:
            start = max(0, idx - 80)
            end = min(len(text), idx + len(name) + 80)
            return "..." + text[start:end] + "..."

        return text[:200]


    # ==========================================================================
    # State changes
    # ==========================================================================

    # Extract states per-sentence with negation detection and dep-based subject finding
    def _extract_states(self, doc: Doc, all_names: set[str], alias_map: dict[str, str]) -> list[ExtractedStateChange]:
        states: list[ExtractedStateChange] = []
        seen_state_keys: set[tuple[str, str]] = set()

        for sent in doc.sents:
            sent_lower = sent.text.lower()
            for pattern_str, state_info in STATE_PATTERNS.items():
                match = re.search(pattern_str, sent_lower)
                if not match:
                    continue

                # Check negation before accepting the state
                matched_text = match.group(0)
                if self._is_state_negated(sent, matched_text):
                    logger.debug(f"Skipping negated state '{state_info['state_key']}' in: {sent.text.strip()[:80]}")
                    continue

                # Use dep parse to find the actual subject, with fallback
                affected = self._find_affected_entity_v2(sent, matched_text, all_names)
                if not affected:
                    continue

                affected = self._resolve_name(affected, alias_map)
                state_key = state_info["state_key"]

                # Avoid duplicate (entity, state) pairs
                key = (affected.lower(), state_key)
                if key in seen_state_keys:
                    continue
                seen_state_keys.add(key)

                severity = self._compute_state_severity(state_info)

                states.append(ExtractedStateChange(
                    entity_name=affected,
                    state_key=state_key,
                    category=state_info["category"],
                    state_value=state_key,
                    severity=severity,
                    implications=state_info["implications"],
                ))

                logger.debug(f"Found state (affected: {affected}, key: {state_key}, category: {state_info['category']}, severity: {severity})")

        return states

    def _is_state_negated(self, sent: Span, matched_text: str) -> bool:
        matched_lower = matched_text.strip().lower()
        for token in sent:
            if token.text.lower() == matched_lower or token.lemma_.lower() == matched_lower:
                if self._is_negated(token):
                    return True
            # Handle multi-word matches: check first word
            if matched_lower.startswith(token.text.lower()) and " " in matched_lower:
                if self._is_negated(token):
                    return True
        return False

    def _find_affected_entity_v2(self, sent: Span, matched_text: str, all_names: set[str]) -> str | None:
        matched_lower = matched_text.strip().lower()

        # Strategy 1: find the matched state token, walk dep tree to its subject
        for token in sent:
            if token.text.lower() == matched_lower or token.lemma_.lower() == matched_lower:
                subject = self._find_subject_of_token(token, all_names)
                if subject:
                    return subject

        # Strategy 2: fallback to existing heuristic (PER first, then LOC/ORG, then known names)
        return self._entity_from_sent(sent, all_names)

    @staticmethod
    def _compute_state_severity(state_info: dict) -> float:
        state_key = state_info["state_key"]
        if state_key in SEVERITY_OVERRIDES:
            return SEVERITY_OVERRIDES[state_key]
        return SEVERITY_BY_CATEGORY.get(state_info["category"], 0.5)

    def _entity_from_sent(self, sent: Span, all_names: set[str]) -> str | None:
        # Prefer people first
        for ent in sent.ents:
            if ent.label_ == "PER":
                return ent.text
        for ent in sent.ents:
            if ent.label_ in ("LOC", "ORG", "FAC"):
                return ent.text
        sent_lower = sent.text.lower()

        return next((name for name in all_names if name in sent_lower), None)


    # ==========================================================================
    # Relationships
    # ==========================================================================

    # Extract relationships from processed document
    def _extract_relationships(self, doc: Doc, all_names: set[str], alias_map: dict[str, str]) -> list[ExtractedRelationship]:
        relationships: list[ExtractedRelationship] = []

        for sent in doc.sents:
            sent_text = sent.text.lower()

            # Pattern-based relationship detection
            for pattern, rel_type in RELATIONSHIP_PATTERNS.items():
                match = re.search(pattern, sent_text)
                if match:
                    entities_in_sent = [ent for ent in sent.ents if ent.label_ in ("PER", "LOC", "ORG", "FAC")]
                    known_in_sent = [n for n in all_names if n in sent_text]

                    all_refs = [self._resolve_name(e.text, alias_map) for e in entities_in_sent] + [self._resolve_name(n, alias_map) for n in known_in_sent]
                    unique_refs = list(dict.fromkeys(all_refs))

                    if len(unique_refs) >= 2:
                        # Try dep-based source/target assignment
                        source, target = self._assign_roles_by_dep(sent, all_names, alias_map)
                        if not source or not target or source == target:
                            # Fallback: assign by position relative to pattern match
                            source, target = self._assign_roles_by_position(match, sent_text, unique_refs)
                        if not source or not target or source == target:
                            # Last resort: order of appearance
                            source, target = unique_refs[0], unique_refs[1]

                        relationships.append(ExtractedRelationship(
                            source_name=source,
                            target_name=target,
                            relationship_type=rel_type,
                            details=sent.text.strip()[:200],
                        ))

                        logger.debug(f"Found relationship (source: {source}, target: {target}, type: {rel_type})")

            # Dependency-based: subject → verb → object
            if settings.ENABLE_DEPENDENCY_PARSE:
                dep_rels = self._extract_dep_relationships(sent, all_names, alias_map)
                relationships.extend(dep_rels)

        return self._dedupe_relationships(relationships)

    def _assign_roles_by_dep(self, sent: Span, all_names: set[str], alias_map: dict[str, str]) -> tuple[str | None, str | None]:
        source = None
        target = None
        for token in sent:
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                subj, obj = self._extract_subject_object(token, all_names)
                if subj:
                    source = self._resolve_name(subj, alias_map)
                if obj:
                    target = self._resolve_name(obj, alias_map)
                break
        return source, target

    @staticmethod
    def _assign_roles_by_position(match: re.Match, sent_text: str, candidates: list[str]) -> tuple[str | None, str | None]:
        match_start = match.start()
        before = [c for c in candidates if sent_text.find(c.lower()) < match_start]
        after = [c for c in candidates if sent_text.find(c.lower()) >= match.end()]
        source = before[-1] if before else (candidates[0] if candidates else None)
        target = after[0] if after else (candidates[-1] if len(candidates) > 1 else None)
        return source, target


    # Use dependency parse to find subject-verb-object patterns (including subordinate clauses)
    def _extract_dep_relationships(self, sent: Span, all_names: set[str], alias_map: dict[str, str]) -> list[ExtractedRelationship]:
        results = []
        for token in sent:
            if token.pos_ != "VERB":
                continue
            # Include ROOT and subordinate verbs
            if token.dep_ not in ("ROOT", "xcomp", "ccomp", "advcl", "conj", "relcl"):
                continue
            rel = self._build_dep_relationship(token, sent, all_names, alias_map)
            if rel:
                results.append(rel)
        return results

    def _build_dep_relationship(self, token: Token, sent: Span, all_names: set[str], alias_map: dict[str, str]) -> ExtractedRelationship | None:
        subject, obj = self._extract_subject_object(token, all_names)
        if not subject or not obj or subject == obj:
            return None

        subject = self._resolve_name(subject, alias_map)
        obj = self._resolve_name(obj, alias_map)
        if subject == obj:
            return None

        # Map Italian verb lemma to relationship type
        rel_type = VERB_TO_RELATIONSHIP.get(token.lemma_)
        if not rel_type:
            return None

        return ExtractedRelationship(
            source_name=subject,
            target_name=obj,
            relationship_type=rel_type,
            details=sent.text.strip()[:200],
        )

    def _extract_subject_object(self, token: Token, all_names: set[str]) -> tuple[str | None, str | None]:
        subject = None
        obj = None
        for child in token.children:
            if child.dep_ in ("nsubj", "nsubj:pass"):
                subject = self._resolve_entity_name(child, all_names)
            elif child.dep_ in ("obj", "dobj", "iobj"):
                obj = self._resolve_entity_name(child, all_names)
            elif child.dep_ == "obl" and not obj:
                obj = self._resolve_entity_name(child, all_names)

        return subject, obj


    # Resolve a token to an entity name (checking NER, pronouns, and known names)
    def _resolve_entity_name(self, token: Token, all_names: set[str]) -> str | None:
        # Check if token is part of a named entity
        if token.ent_type_ in ("PER", "LOC", "ORG", "FAC"):
            for ent in token.doc.ents:
                if token.i >= ent.start and token.i < ent.end:
                    return ent.text

        # Pronoun resolution: resolve lui/lei/egli/ella to nearest prior PER entity
        if token.pos_ == "PRON":
            resolved = self._resolve_pronoun(token, token.doc, all_names)
            if resolved:
                return resolved

        # Check subtree for entity
        subtree_text = " ".join(t.text for t in token.subtree)
        for name in all_names:
            if name in subtree_text.lower():
                return name

        return None

    def _resolve_pronoun(self, token: Token, doc: Doc, all_names: set[str]) -> str | None:
        PRONOUNS_3P = {"lui", "lei", "egli", "ella", "esso", "essa", "lo", "la", "gli", "le"}
        lemma = token.lemma_.lower()
        if lemma not in PRONOUNS_3P:
            return None

        # Search backwards for the nearest PER entity (up to 2 sentences back)
        sents = list(doc.sents)
        current_idx = next((i for i, s in enumerate(sents) if s.start <= token.i < s.end), 0)

        for sent_idx in range(current_idx, max(-1, current_idx - 3), -1):
            sent = sents[sent_idx]
            for ent in reversed(list(sent.ents)):
                if ent.label_ == "PER" and ent.end <= token.i:
                    return ent.text

        return None


    @staticmethod
    def _dedupe_relationships(rels: list[ExtractedRelationship]) -> list[ExtractedRelationship]:
        seen: set[tuple[str, str, str]] = set()
        result = []
        for r in rels:
            key = (r.source_name.lower(), r.target_name.lower(), r.relationship_type)
            if key not in seen:
                seen.add(key)
                result.append(r)

        return result


    # ==========================================================================
    # Events
    # ==========================================================================

    # Extract events from processed document
    def _extract_events(self, doc: Doc, all_names: set[str], alias_map: dict[str, str]) -> list[ExtractedEvent]:
        return [
            event for sent in doc.sents
            if (event := self._detect_event(sent, all_names, alias_map))
        ]

    def _detect_event(self, sent: Span, all_names: set[str], alias_map: dict[str, str]) -> ExtractedEvent | None:
        sent_lower = sent.text.lower()
        event_type = self._match_event_type(sent_lower)
        if not event_type:
            return None
        caused_by, affected = self._extract_event_participants(sent, all_names, alias_map)

        logger.debug(f"Found event (caused by: {caused_by}, affected: {affected}, type: {event_type}, description: {sent.text.strip()[:80]})")

        return ExtractedEvent(
            description=sent.text.strip(),
            caused_by=caused_by,
            affected_entities=list(dict.fromkeys(affected)),
            event_type=event_type,
        )

    def _match_event_type(self, text: str) -> str | None:
        for pattern, event_type in EVENT_PATTERNS.items():
            if re.search(pattern, text):
                return event_type

        return None

    def _extract_event_participants(self, sent: Span, all_names: set[str], alias_map: dict[str, str]) -> tuple[str, list[str]]:
        caused_by, affected = self._participants_from_deps(sent, all_names)
        caused_by, affected = self._enrich_from_ner(sent, caused_by, affected)

        # Resolve aliases
        caused_by = self._resolve_name(caused_by, alias_map) if caused_by else ""
        affected = [self._resolve_name(a, alias_map) for a in affected]
        # Remove duplicates after alias resolution
        affected = list(dict.fromkeys(a for a in affected if a != caused_by))

        return caused_by, affected

    def _participants_from_deps(self, sent: Span, all_names: set[str]) -> tuple[str, list[str]]:
        caused_by = ""
        affected: list[str] = []

        for token in sent:
            if token.pos_ not in ("PROPN", "NOUN"):
                continue
            name = self._resolve_entity_name(token, all_names)
            if not name:
                continue

            if token.dep_ == "nsubj":
                caused_by = name
            elif token.dep_ == "nsubj:pass":
                # Passive voice: subject is the affected entity, not the agent
                affected.append(name)
            elif token.dep_ in ("obj", "dobj"):
                affected.append(name)
            elif token.dep_ == "obl":
                # Check if this is an agent in passive construction (introduced by "da")
                has_da = any(
                    child.dep_ == "case" and child.lemma_ in ("da", "dal", "dalla", "dai", "dalle", "degli", "dello")
                    for child in token.children
                )
                if has_da and not caused_by:
                    caused_by = name
                elif not has_da:
                    affected.append(name)

        return caused_by, affected

    def _enrich_from_ner(self, sent: Span, caused_by: str, affected: list[str]) -> tuple[str, list[str]]:
        for ent in sent.ents:
            if ent.label_ != "PER":
                continue
            if not caused_by:
                caused_by = ent.text
            elif ent.text.lower() != caused_by.lower():
                affected.append(ent.text)

        return caused_by, affected


    # ==========================================================================
    # Knowledge
    # ==========================================================================

    # Extract knowledge from processed document
    def _extract_knowledge(self, doc: Doc, all_names: set[str], alias_map: dict[str, str]) -> list[ExtractedKnowledge]:
        knowledge: list[ExtractedKnowledge] = []

        for sent in doc.sents:
            sent_lower = sent.text.lower()

            ktype = None
            for pattern, t in KNOW_PATTERNS:
                if re.search(pattern, sent_lower):
                    ktype = t
                    break
            if not ktype:
                continue

            # Find the knowledge holder using dep parse, falling back to first PER
            character_name = self._find_knowledge_holder(sent, all_names)
            if not character_name:
                continue
            character_name = self._resolve_name(character_name, alias_map)

            # Find the knowledge subject (another entity or clause text)
            subject_name = self._find_knowledge_subject(sent, character_name, all_names)
            if not subject_name:
                subject_name = self._extract_clause_subject(sent)
            if not subject_name:
                continue
            subject_name = self._resolve_name(subject_name, alias_map)

            if character_name.lower() == subject_name.lower():
                continue

            knowledge.append(
                ExtractedKnowledge(
                    character_name=character_name,
                    subject_name=subject_name,
                    knowledge_type=ktype,
                    details=sent.text.strip()[:200],
                )
            )

            logger.debug(f"Found knowledge (character: {character_name}, type: {ktype}, subject: {subject_name})")

        return knowledge

    def _find_knowledge_holder(self, sent: Span, all_names: set[str]) -> str | None:
        # Try dep parse: subject of the knowing verb
        for token in sent:
            if token.dep_ in ("nsubj", "nsubj:pass") and token.head.pos_ == "VERB":
                name = self._resolve_entity_name(token, all_names)
                if name:
                    return name
        # Fallback: first PER or ORG entity
        for ent in sent.ents:
            if ent.label_ in ("PER", "ORG"):
                return ent.text
        return None

    def _find_knowledge_subject(self, sent: Span, holder_name: str, all_names: set[str]) -> str | None:
        # Look for another entity in the sentence that isn't the holder
        for ent in sent.ents:
            if ent.label_ in ("PER", "LOC", "ORG") and ent.text.lower() != holder_name.lower():
                return ent.text
        sent_lower = sent.text.lower()
        for name in all_names:
            if name in sent_lower and name != holder_name.lower():
                return name
        return None

    def _extract_clause_subject(self, sent: Span) -> str | None:
        # Extract subject from subordinate clause when no named entity is found
        for token in sent:
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                for child in token.children:
                    if child.dep_ in ("ccomp", "xcomp"):
                        clause = " ".join(t.text for t in child.subtree)
                        if len(clause) > 3:
                            return clause[:80]
        return None


    # ==========================================================================
    # Facts
    # ==========================================================================

    # Extract general world-building facts from descriptive sentences using scoring
    def _extract_facts(self, doc: Doc) -> list[str]:
        scored_facts: list[tuple[int, str]] = []

        for sent in doc.sents:
            text = sent.text.strip()
            if len(text) < 20 or len(text) > 300:
                continue

            score = self._compute_fact_score(sent)
            if score >= 2:
                scored_facts.append((score, text))

                logger.debug(f"Found fact (score: {score}, text: {text[:80]})")

        # Sort by score descending, then by length
        scored_facts.sort(key=lambda x: (x[0], len(x[1])), reverse=True)
        return [text for _, text in scored_facts[:15]]

    @staticmethod
    def _compute_fact_score(sent: Span) -> int:
        score = 0

        has_adj = any(t.pos_ == "ADJ" for t in sent)
        has_location = any(e.label_ in ("LOC", "GPE", "FAC") for e in sent.ents)
        has_person = any(e.label_ == "PER" for e in sent.ents)
        has_temporal = (
            any(e.label_ in ("DATE", "TIME") for e in sent.ents) or
            any(t.lemma_ in ("anno", "giorno", "mese", "secolo", "epoca", "era", "prima", "dopo", "durante") for t in sent)
        )
        has_quantity = any(e.label_ in ("CARDINAL", "QUANTITY", "PERCENT") for e in sent.ents)
        has_description_verb = any(
            t.lemma_ in ("essere", "sembrare", "apparire", "diventare", "restare", "rimanere")
            for t in sent if t.pos_ in ("VERB", "AUX")
        )

        if has_adj:
            score += 1
        if has_location:
            score += 1
        if has_temporal:
            score += 1
        if has_quantity:
            score += 1
        if has_person and has_adj and has_description_verb:
            score += 2  # Character description: strong signal
        if has_description_verb and not ExtractorAgent._has_strong_action_verb(sent):
            score += 1

        return score

    @staticmethod
    def _has_strong_action_verb(sent: Span) -> bool:
        ACTION_LEMMAS = {
            "attaccare", "combattere", "uccidere", "fuggire", "correre",
            "sparare", "colpire", "pugnalare", "esplodere", "crollare",
            "aggredire", "assalire", "ferire",
        }
        return any(t.lemma_ in ACTION_LEMMAS for t in sent if t.pos_ == "VERB")
