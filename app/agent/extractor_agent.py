from app.core.config import settings
from app.core.logger import logger
from app.model.extraction_response import ExtractionResponse, ExtractedEntity, ExtractedStateChange, ExtractedRelationship, ExtractedEvent, ExtractedKnowledge
from spacy.language import Language
from spacy.tokens import Doc, Span, Token
from app.agent.constants import SPACY_LABEL_MAP, STATE_PATTERNS, RELATIONSHIP_PATTERNS, VERB_TO_RELATIONSHIP, EVENT_PATTERNS, KNOW_PATTERNS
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
        raw_entities = self._extract_entities(doc, known)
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
    # Entity deduplication
    # ==========================================================================

    # Merge entities that are short forms of each other and returns deduplicated list and alias_map: {short_lower: canonical_name}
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
    def _extract_entities(self, doc: Doc, known: set[str]) -> list[ExtractedEntity]:
        entities: list[ExtractedEntity] = []
        seen: set[str] = set()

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

            logger.debug(f"Found entity (name: {name}, type: {entity_type}, description: {description})")

            seen.add(name_lower)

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

    # Extract states from processed document
    def _extract_states(self, doc: Doc, all_names: set[str], alias_map: dict[str, str]) -> list[ExtractedStateChange]:
        states: list[ExtractedStateChange] = []
        text_lower = doc.text.lower()
        for pattern_str, state_info in STATE_PATTERNS.items():
            if re.search(pattern_str, text_lower):
                affected = self._find_affected_entity(doc, pattern_str, all_names)
                if affected:
                    affected = self._resolve_name(affected, alias_map)
                    states.append(ExtractedStateChange(
                        entity_name=affected,
                        state_key=state_info["state_key"],
                        category=state_info["category"],
                        state_value=state_info["state_key"],
                        severity=0.6,
                        implications=state_info["implications"],
                    ))

                    logger.debug(f"Found state (affected: {affected}, key: {state_info['state_key']}, category: {state_info['category']})")

        return states


    # Find which entity is most likely affected by a state pattern
    def _find_affected_entity(self, doc: Doc, pattern: str, all_names: set[str]) -> str | None:
        matching_sents = (s for s in doc.sents if re.search(pattern, s.text.lower()))
        for sent in matching_sents:
            result = self._entity_from_sent(sent, all_names)
            if result:
                return result

        return None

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

                    # Need at least 2 entity references for a relationship
                    all_refs = [self._resolve_name(e.text, alias_map) for e in entities_in_sent] + [self._resolve_name(n, alias_map) for n in known_in_sent]
                    unique_refs = list(dict.fromkeys(all_refs))  # dedupe preserving order

                    if len(unique_refs) >= 2:
                        relationships.append(ExtractedRelationship(
                            source_name=unique_refs[0],
                            target_name=unique_refs[1],
                            relationship_type=rel_type,
                            details=sent.text.strip()[:200],
                        ))

                        logger.debug(f"Found relationship (source: {unique_refs[0]}, target: {unique_refs[1]}, type: {rel_type})")

            # Dependency-based: subject → verb → object
            if settings.ENABLE_DEPENDENCY_PARSE:
                dep_rels = self._extract_dep_relationships(sent, all_names, alias_map)
                relationships.extend(dep_rels)

        return self._dedupe_relationships(relationships)


    # Use dependency parse to find subject-verb-object patterns
    def _extract_dep_relationships(self, sent: Span, all_names: set[str], alias_map: dict[str, str]) -> list[ExtractedRelationship]:
        root_verbs = (t for t in sent if t.dep_ == "ROOT" and t.pos_ == "VERB")

        return [
            rel for token in root_verbs
            if (rel := self._build_dep_relationship(token, sent, all_names, alias_map))
        ]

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


    # Resolve a token to an entity name (checking NER and known names)
    def _resolve_entity_name(self, token: Token, all_names: set[str]) -> str | None:
        # Check if token is part of a named entity
        if token.ent_type_ in ("PER", "LOC", "ORG", "FAC"):

            # Get the full entity span
            for ent in token.doc.ents:
                if token.i >= ent.start and token.i < ent.end:
                    return ent.text

        # Check subtree for entity
        subtree_text = " ".join(t.text for t in token.subtree)
        for name in all_names:
            if name in subtree_text.lower():
                return name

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

        logger.debug(f"Found event (caused by: {caused_by}, affected: {affected}, type: {event_type}, description: {sent.text.strip()})")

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
            if token.dep_ in ("nsubj", "nsubj:pass"):
                caused_by = name
            elif token.dep_ in ("obj", "dobj"):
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
    def _extract_knowledge(self, doc: Doc, _all_names: set[str], alias_map: dict[str, str]) -> list[ExtractedKnowledge]:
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

            ents = list(sent.ents)
            character_name = next((e.text for e in ents if e.label_ == "PER"), None)
            if not character_name:
                continue

            subjects = [e.text for e in ents if e.label_ in ("PER", "LOC", "ORG")]
            if len(subjects) < 2:
                continue

            character_name = self._resolve_name(character_name, alias_map)
            subject_name = self._resolve_name(subjects[1], alias_map)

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


    # ==========================================================================
    # Facts
    # ==========================================================================

    # Extract general world-building facts from descriptive sentences
    def _extract_facts(self, doc: Doc) -> list[str]:
        facts: list[str] = []
        for sent in doc.sents:
            text = sent.text.strip()

            # Skip if too short or too long
            if len(text) < 20 or len(text) > 300:
                continue

            # Descriptive sentences (contains adjectives/descriptions, no strong action verbs)
            has_description = any(t.pos_ == "ADJ" for t in sent)
            has_location = any(e.label_ in ("LOC", "GPE", "FAC") for e in sent.ents)

            if has_description and has_location:
                facts.append(text)

                logger.debug(f"Found fact ({text})")

        # Limit facts
        return facts[:10]
