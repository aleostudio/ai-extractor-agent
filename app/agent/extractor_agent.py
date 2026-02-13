from dataclasses import dataclass, field
from app.core.config import settings
from app.core.logger import logger
from app.model.extraction_response import (ExtractionResponse, ExtractedEntity, ExtractedStateChange, ExtractedRelationship, ExtractedEvent, ExtractedKnowledge)
from spacy.language import Language
from spacy.tokens import Doc, Span, Token
from spacy.matcher import PhraseMatcher
from app.agent.constants import (
    SPACY_LABEL_MAP, STATE_PATTERNS, RELATIONSHIP_PATTERNS,
    VERB_TO_RELATIONSHIP, EVENT_PATTERNS, KNOW_PATTERNS,
    PROPN_STOPWORDS, NEGATION_LEMMAS,
    SEVERITY_BY_CATEGORY, SEVERITY_OVERRIDES,
    PRONOUNS_3P, PASSIVE_AGENT_LEMMAS,
    ENTITY_LABELS, PERSON_LABELS,
    KNOWLEDGE_HOLDER_LABELS, KNOWLEDGE_SUBJECT_LABELS,
    SUBJECT_DEPS, OBJECT_DEPS, VERB_CLAUSE_DEPS,
    ACTION_LEMMAS, TEMPORAL_LEMMAS, DESCRIPTION_VERB_LEMMAS,
    FACT_MIN_LENGTH, FACT_MAX_LENGTH, FACT_MIN_SCORE, FACT_MAX_RESULTS,
)
import spacy
import time
import re


@dataclass
class NameResolver:
    alias_map: dict[str, str] = field(default_factory=dict)
    case_map: dict[str, str] = field(default_factory=dict)


    def resolve(self, name: str) -> str:
        return self.alias_map.get(name.lower(), name)


    def proper_case(self, name: str) -> str:
        resolved = self.alias_map.get(name.lower(), name)

        return self.case_map.get(resolved.lower(), resolved)


class ExtractorAgent:

    def __init__(self, model: str):
        self._nlp: Language = spacy.load(model)
        logger.info(f"SpaCy model loaded ({model})")


    def extract(self, text: str, known_entity_names: list[str] | None = None, language: str = "it") -> ExtractionResponse:
        logger.debug(f"Incoming text: {text}")
        logger.info("Extraction started")
        t0 = time.perf_counter()

        known_original = set(known_entity_names or [])
        known_lower = {n.lower() for n in known_original}
        doc = self._nlp(text)

        phrase_matcher = self._build_phrase_matcher(known_original) if known_original else None
        raw_entities = self._extract_entities(doc, known_lower, phrase_matcher)
        entities, alias_map = self._deduplicate_entities(raw_entities, known_original)

        all_names = {n.lower() for n in known_original} | {e.name.lower() for e in entities}
        case_map = self._build_case_map(known_original, entities)
        resolver = NameResolver(alias_map=alias_map, case_map=case_map)

        state_changes = self._extract_states(doc, all_names, resolver)
        relationships = self._extract_relationships(doc, all_names, resolver)
        events = self._extract_events(doc, all_names, resolver)
        knowledge = self._extract_knowledge(doc, all_names, resolver)
        facts = self._extract_facts(doc)

        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        logger.info(f"Extraction completed in {elapsed}ms")

        return ExtractionResponse(
            entities=entities,
            state_changes=state_changes,
            relationships=relationships,
            events=events,
            knowledge_updates=knowledge,
            facts=facts,
            language=language,
            sentences_analyzed=len(list(doc.sents)),
            processing_time_ms=elapsed,
        )


    @staticmethod
    def _build_case_map(known_original: set[str], entities: list[ExtractedEntity]) -> dict[str, str]:
        case_map: dict[str, str] = {}
        for n in known_original:
            case_map[n.lower()] = n

        for e in entities:
            case_map[e.name.lower()] = e.name

        return case_map


    def _build_phrase_matcher(self, names: set[str]) -> PhraseMatcher:
        matcher = PhraseMatcher(self._nlp.vocab, attr="LOWER")
        patterns = [self._nlp.make_doc(name) for name in names if name.strip()]
        if patterns:
            matcher.add("KNOWN_ENTITIES", patterns)

        return matcher


    @staticmethod
    def _is_negated(token: Token) -> bool:
        def has_negation(node: Token) -> bool:
            return any(
                child.dep_ == "advmod" and child.lemma_ in NEGATION_LEMMAS
                for child in node.children
            )

        if has_negation(token):
            return True

        head = token.head

        if token.dep_ in ("amod", "acomp", "attr", "conj") and head.pos_ in ("VERB", "AUX"):
            return has_negation(head)

        if head.pos_ == "AUX":
            return has_negation(head)

        return False


    def _find_subject_of_token(self, token: Token, all_names: set[str]) -> str | None:
        def resolve_from(node: Token) -> str | None:
            for child in node.children:
                if child.dep_ in SUBJECT_DEPS:
                    name = self._resolve_entity_name(child, all_names)
                    if name:
                        return name
            return None

        head = token.head
        if head.pos_ in ("AUX", "VERB"):
            name = resolve_from(head)
            if name:
                return name

        if token.dep_ == "ROOT" or token.pos_ == "VERB":
            return resolve_from(token)

        return None


    def _resolve_entity_name(self, token: Token, all_names: set[str]) -> str | None:
        if token.ent_type_ in ENTITY_LABELS:
            for ent in token.doc.ents:
                if token.i >= ent.start and token.i < ent.end:
                    return ent.text

        if token.pos_ == "PRON":
            resolved = self._resolve_pronoun(token, token.doc)
            if resolved:
                return resolved

        subtree_text = " ".join(t.text for t in token.subtree)
        subtree_lower = subtree_text.lower()
        for name in all_names:
            idx = subtree_lower.find(name)
            if idx >= 0:
                return subtree_text[idx:idx + len(name)]

        return None


    @staticmethod
    def _resolve_pronoun(token: Token, doc: Doc) -> str | None:
        if token.lemma_.lower() not in PRONOUNS_3P:
            return None

        sents = list(doc.sents)
        current_idx = next((i for i, s in enumerate(sents) if s.start <= token.i < s.end), 0)

        for sent_idx in range(current_idx, max(-1, current_idx - 3), -1):
            for ent in reversed(list(sents[sent_idx].ents)):
                if ent.label_ in PERSON_LABELS and ent.end <= token.i:
                    return ent.text

        return None


    # ==========================================================================
    # Entities
    # ==========================================================================

    def _extract_entities(self, doc: Doc, known: set[str], _phrase_matcher: PhraseMatcher | None = None) -> list[ExtractedEntity]:
        seen: set[str] = set()
        entities = self._extract_ner_entities(doc, known, seen)
        entities += self._extract_propn_entities(doc, known, seen)

        return entities


    def _extract_ner_entities(self, doc: Doc, known: set[str], seen: set[str]) -> list[ExtractedEntity]:
        entities: list[ExtractedEntity] = []
        for ent in doc.ents:
            name = ent.text.strip()
            name_lower = name.lower()
            if name_lower in known or name_lower in seen or len(name) < 2:
                continue

            entity_type = SPACY_LABEL_MAP.get(ent.label_, "")
            if not entity_type:
                continue

            entities.append(ExtractedEntity(
                name=name,
                entity_type=entity_type,
                description=self._build_entity_description(name, ent.sent),
                confidence=1.0,
                spacy_label=ent.label_,
                start_char=ent.start_char,
                end_char=ent.end_char,
            ))

            seen.add(name_lower)

        return entities


    def _extract_propn_entities(self, doc: Doc, known: set[str], seen: set[str]) -> list[ExtractedEntity]:
        entities: list[ExtractedEntity] = []
        i = 0
        while i < len(doc):
            token = doc[i]
            if token.pos_ != "PROPN" or token.ent_type_ != "":
                i += 1
                continue

            name_tokens = [token]
            j = i + 1

            while j < len(doc) and doc[j].pos_ == "PROPN" and doc[j].ent_type_ == "":
                name_tokens.append(doc[j])
                j += 1

            name = " ".join(t.text for t in name_tokens)
            name_lower = name.lower()

            if name_lower not in seen and name_lower not in known and len(name) >= 2 and name_lower not in PROPN_STOPWORDS:
                entities.append(ExtractedEntity(
                    name=name,
                    entity_type="character",
                    description=self._build_entity_description(name, token.sent),
                    confidence=0.7,
                    spacy_label="PROPN_HEURISTIC",
                    start_char=name_tokens[0].idx,
                    end_char=name_tokens[-1].idx + len(name_tokens[-1].text),
                ))

                seen.add(name_lower)
            i = j

        return entities


    @staticmethod
    def _build_entity_description(name: str, sent: Span) -> str:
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
    # Deduplication
    # ==========================================================================

    def _deduplicate_entities(self, entities: list[ExtractedEntity], known: set[str]) -> tuple[list[ExtractedEntity], dict[str, str]]:
        alias_map: dict[str, str] = {}

        surviving: list[ExtractedEntity] = []
        for ent in entities:
            canonical = self._find_canonical_name(ent.name, known)
            if canonical:
                alias_map[ent.name.lower()] = canonical
                alias_map[canonical.lower()] = canonical
            else:
                surviving.append(ent)

        surviving.sort(key=lambda e: len(e.name), reverse=True)
        deduplicated: list[ExtractedEntity] = []
        canonical_names: list[str] = []

        for ent in surviving:
            match = self._find_canonical_name(ent.name, set(canonical_names))
            if match:
                alias_map[ent.name.lower()] = match
                alias_map[match.lower()] = match
                for existing in deduplicated:
                    if existing.name.lower() == match.lower():
                        existing.description = self._merge_descriptions(existing.description, ent.description)
                        break
            else:
                deduplicated.append(ent)
                canonical_names.append(ent.name)

        return deduplicated, alias_map


    def _find_canonical_name(self, name: str, candidates: set[str]) -> str | None:
        name_lower = name.lower()
        name_parts = name_lower.split()
        for candidate in candidates:
            candidate_str = str(candidate).lower()
            candidate_parts = candidate_str.split()

            if name_lower == candidate_str:
                return self._original_case(candidate_str, candidates)

            if name_lower in candidate_parts:
                return self._original_case(candidate, candidates)

            if candidate_str in name_parts:
                return name

            if self._shares_edge_short_long(name_parts, candidate_parts):
                return name if len(name) >= len(candidate_str) else self._original_case(candidate, candidates)

        return None


    @staticmethod
    def _shares_edge_short_long(name_parts: list[str], candidate_parts: list[str]) -> bool:
        if len(name_parts) == 1 and len(candidate_parts) >= 2:
            return name_parts[0] in (candidate_parts[0], candidate_parts[-1])

        if len(candidate_parts) == 1 and len(name_parts) >= 2:
            return candidate_parts[0] in (name_parts[0], name_parts[-1])

        return False


    @staticmethod
    def _original_case(name_lower: str, candidates: set[str]) -> str:
        for c in candidates:
            if c.lower() == name_lower.lower():
                return c

        return name_lower


    @staticmethod
    def _merge_descriptions(existing: str, new: str) -> str:
        if not new or new in existing:
            return existing

        if existing in new:
            return new

        return f"{existing} {new}"


    # ==========================================================================
    # States
    # ==========================================================================

    def _extract_states(self, doc: Doc, all_names: set[str], resolver: NameResolver) -> list[ExtractedStateChange]:
        states: list[ExtractedStateChange] = []
        seen: set[tuple[str, str]] = set()

        for sent in doc.sents:
            sent_lower = sent.text.lower()

            for pattern_str, state_info in STATE_PATTERNS.items():
                match = re.search(r"\b(?:" + pattern_str + r")\b", sent_lower)
                if not match:
                    continue

                matched_text = match.group(0)
                if self._is_state_negated(sent, matched_text):
                    continue

                affected = self._find_affected_entity(sent, matched_text, all_names)
                if not affected:
                    continue

                affected = resolver.resolve(affected)
                state_key = state_info["state_key"]
                key = (affected.lower(), state_key)
                if key in seen:
                    continue

                seen.add(key)

                states.append(ExtractedStateChange(
                    entity_name=affected,
                    state_key=state_key,
                    category=state_info["category"],
                    state_value=state_key,
                    severity=self._compute_state_severity(state_info),
                    implications=state_info["implications"],
                ))

        return states


    def _is_state_negated(self, sent: Span, matched_text: str) -> bool:
        matched_lower = matched_text.strip().lower()
        for token in sent:
            is_match = token.text.lower() == matched_lower or token.lemma_.lower() == matched_lower
            is_prefix = matched_lower.startswith(token.text.lower()) and " " in matched_lower

            if (is_match or is_prefix) and self._is_negated(token):
                return True

        return False


    def _find_affected_entity(self, sent: Span, matched_text: str, all_names: set[str]) -> str | None:
        matched_lower = matched_text.strip().lower()
        for token in sent:
            if token.text.lower() == matched_lower or token.lemma_.lower() == matched_lower:
                subject = self._find_subject_of_token(token, all_names)
                if subject:
                    return subject

        return self._entity_from_sent(sent, all_names)


    @staticmethod
    def _compute_state_severity(state_info: dict) -> float:
        state_key = state_info["state_key"]
        if state_key in SEVERITY_OVERRIDES:
            return SEVERITY_OVERRIDES[state_key]

        return SEVERITY_BY_CATEGORY.get(state_info["category"], 0.5)


    @staticmethod
    def _entity_from_sent(sent: Span, all_names: set[str]) -> str | None:
        for ent in sent.ents:
            if ent.label_ in PERSON_LABELS:
                return ent.text

        for ent in sent.ents:
            if ent.label_ in ENTITY_LABELS:
                return ent.text

        sent_lower = sent.text.lower()

        return next((name for name in all_names if name in sent_lower), None)


    # ==========================================================================
    # Relationships
    # ==========================================================================

    def _extract_relationships(self, doc: Doc, all_names: set[str], resolver: NameResolver) -> list[ExtractedRelationship]:
        relationships: list[ExtractedRelationship] = []
        last_subject = ""

        for sent in doc.sents:
            rels, sent_subject = self._match_relationships_in_sent(sent, last_subject, all_names, resolver)
            relationships.extend(rels)

            if settings.ENABLE_DEPENDENCY_PARSE:
                relationships.extend(self._extract_dep_relationships(sent, all_names, resolver))

            if sent_subject:
                last_subject = sent_subject
            else:
                last_subject = self._find_sent_subject(sent, all_names, resolver) or last_subject

        return self._dedupe_relationships(relationships)


    def _match_relationships_in_sent(self, sent: Span, last_subject: str, all_names: set[str], resolver: NameResolver) -> tuple[list[ExtractedRelationship], str]:
        relationships: list[ExtractedRelationship] = []
        sent_text = sent.text.lower()
        sent_subject = ""

        for pattern, rel_type in RELATIONSHIP_PATTERNS.items():
            match = re.search(pattern, sent_text)
            if not match:
                continue

            poss_result = self._try_possessive_family(match, sent, rel_type, all_names, resolver, last_subject)
            if poss_result:
                relationships.append(poss_result)
                continue

            unique_refs = self._collect_entity_refs(sent, sent_text, all_names, resolver)

            if len(unique_refs) >= 2:
                source, target = self._resolve_source_target(sent, match, sent_text, unique_refs, last_subject, all_names, resolver)
                relationships.append(ExtractedRelationship(
                    source_name=source, target_name=target,
                    relationship_type=rel_type, details=sent.text.strip()[:200],
                ))
                if source:
                    sent_subject = source

            elif len(unique_refs) == 1 and last_subject:
                source = resolver.proper_case(last_subject)
                target = resolver.proper_case(unique_refs[0])
                if source.lower() != target.lower():
                    relationships.append(ExtractedRelationship(
                        source_name=source, target_name=target,
                        relationship_type=rel_type, details=sent.text.strip()[:200],
                    ))

        return relationships, sent_subject


    def _collect_entity_refs(self, sent: Span, sent_text: str, all_names: set[str], resolver: NameResolver) -> list[str]:
        ner_refs = [resolver.resolve(ent.text) for ent in sent.ents if ent.label_ in ENTITY_LABELS]
        known_refs = [resolver.resolve(resolver.case_map.get(n, n)) for n in all_names if n in sent_text]
        all_refs = [resolver.proper_case(r) for r in ner_refs + known_refs]

        return list(dict.fromkeys(all_refs))


    def _resolve_source_target(self, sent: Span, match: re.Match, sent_text: str, unique_refs: list[str], last_subject: str, all_names: set[str], resolver: NameResolver) -> tuple[str, str]:
        source, target = self._assign_roles_by_dep(sent, all_names, resolver)
        if not source or not target or source == target:
            source, target = self._assign_roles_by_position(match, sent_text, unique_refs)

        if not source or not target or source == target:
            source, target = unique_refs[0], unique_refs[1]

        if source and last_subject and source.lower() != last_subject.lower():
            source_is_person = any(ent.text.lower() == source.lower() and ent.label_ in PERSON_LABELS for ent in sent.ents)
            if not source_is_person:
                old_source = source
                source = last_subject
                if target and target.lower() == last_subject.lower():
                    target = old_source

        return resolver.proper_case(source), resolver.proper_case(target)


    def _try_possessive_family(self, match: re.Match, sent: Span, rel_type: str, all_names: set[str], resolver: NameResolver, last_subject: str) -> ExtractedRelationship | None:
        match_end = match.end()
        target = self._find_entity_after_match(sent, match_end, all_names, resolver)
        if not target:
            return None

        target = resolver.proper_case(resolver.resolve(target))

        source = self._find_possessor(sent, all_names, resolver, last_subject)
        if not source or source.lower() == target.lower():
            return None

        return ExtractedRelationship(
            source_name=source, target_name=target,
            relationship_type=rel_type, details=sent.text.strip()[:200],
        )


    def _find_entity_after_match(self, sent: Span, match_end: int, all_names: set[str], resolver: NameResolver) -> str | None:
        for ent in sent.ents:
            ent_start_in_sent = ent.start_char - sent.start_char
            if ent.label_ in KNOWLEDGE_SUBJECT_LABELS and abs(ent_start_in_sent - match_end) <= 2:
                return ent.text

        remaining = sent.text.lower()[match_end:].strip()

        for name in all_names:
            if remaining.startswith(name):
                return resolver.case_map.get(name, name)

        return None


    def _find_possessor(self, sent: Span, all_names: set[str], resolver: NameResolver, last_subject: str) -> str | None:
        for token in sent:
            if token.dep_ == "nsubj" and token.pos_ in ("PROPN", "NOUN"):
                name = self._resolve_entity_name(token, all_names)
                if name:
                    return resolver.proper_case(resolver.resolve(name))

        if last_subject:
            return resolver.proper_case(last_subject)

        return None


    def _assign_roles_by_dep(self, sent: Span, all_names: set[str], resolver: NameResolver) -> tuple[str | None, str | None]:
        for token in sent:
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                subj, obj = self._extract_subject_object(token, all_names)
                source = resolver.resolve(subj) if subj else None
                target = resolver.resolve(obj) if obj else None
                return source, target

        return None, None


    @staticmethod
    def _assign_roles_by_position(match: re.Match, sent_text: str, candidates: list[str]) -> tuple[str | None, str | None]:
        match_start = match.start()
        before = [c for c in candidates if sent_text.find(c.lower()) < match_start]
        after = [c for c in candidates if sent_text.find(c.lower()) >= match.end()]

        source = None
        if before:
            source = before[-1]
        elif candidates:
            source = candidates[0]

        target = None
        if after:
            target = after[0]
        elif len(candidates) > 1:
            target = candidates[-1]

        return source, target


    def _extract_dep_relationships(self, sent: Span, all_names: set[str], resolver: NameResolver) -> list[ExtractedRelationship]:
        results = []
        for token in sent:
            if token.pos_ == "VERB" and token.dep_ in VERB_CLAUSE_DEPS:
                rel = self._build_dep_relationship(token, sent, all_names, resolver)
                if rel:
                    results.append(rel)

        return results


    def _build_dep_relationship(self, token: Token, sent: Span, all_names: set[str], resolver: NameResolver) -> ExtractedRelationship | None:
        subject, obj = self._extract_subject_object(token, all_names)
        if not subject or not obj or subject == obj:
            return None

        subject = resolver.resolve(subject)
        obj = resolver.resolve(obj)
        if subject == obj:
            return None

        rel_type = VERB_TO_RELATIONSHIP.get(token.lemma_)
        if not rel_type:
            return None

        return ExtractedRelationship(
            source_name=subject, target_name=obj,
            relationship_type=rel_type, details=sent.text.strip()[:200],
        )


    def _extract_subject_object(self, token: Token, all_names: set[str]) -> tuple[str | None, str | None]:
        subject = None
        obj = None
        for child in token.children:
            if child.dep_ in SUBJECT_DEPS:
                subject = self._resolve_entity_name(child, all_names)
            elif child.dep_ in OBJECT_DEPS:
                obj = self._resolve_entity_name(child, all_names)
            elif child.dep_ == "obl" and not obj:
                obj = self._resolve_entity_name(child, all_names)

        return subject, obj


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

    def _extract_events(self, doc: Doc, all_names: set[str], resolver: NameResolver) -> list[ExtractedEvent]:
        events = []
        last_subject = ""

        for sent in doc.sents:
            event = self._detect_event(sent, all_names, resolver, last_subject)
            if event:
                if event.caused_by:
                    event.caused_by = resolver.proper_case(event.caused_by)
                event.affected_entities = [resolver.proper_case(a) for a in event.affected_entities]
                events.append(event)
                if event.caused_by:
                    last_subject = event.caused_by
            else:
                last_subject = self._find_sent_subject(sent, all_names, resolver) or last_subject

        return events


    def _detect_event(self, sent: Span, all_names: set[str], resolver: NameResolver, last_subject: str = "") -> ExtractedEvent | None:
        event_type = self._match_event_type(sent.text.lower())
        if not event_type:
            return None

        caused_by, affected = self._extract_event_participants(sent, all_names, resolver)
        if not caused_by and last_subject:
            caused_by = last_subject
            affected = [a for a in affected if a.lower() != caused_by.lower()]

        return ExtractedEvent(
            description=sent.text.strip(),
            caused_by=caused_by,
            affected_entities=list(dict.fromkeys(affected)),
            event_type=event_type,
        )


    @staticmethod
    def _match_event_type(text: str) -> str | None:
        for pattern, event_type in EVENT_PATTERNS.items():
            if re.search(pattern, text):
                return event_type

        return None


    def _extract_event_participants(self, sent: Span, all_names: set[str], resolver: NameResolver) -> tuple[str, list[str]]:
        caused_by, affected = self._participants_from_deps(sent, all_names)
        has_dep_subject = bool(caused_by)
        caused_by, affected = self._enrich_from_ner(sent, caused_by, affected, assign_caused_by=has_dep_subject)
        caused_by = resolver.resolve(caused_by) if caused_by else ""
        affected = [resolver.resolve(a) for a in affected]

        return caused_by, self._dedupe_list_ci(affected, exclude=caused_by)


    @staticmethod
    def _dedupe_list_ci(items: list[str], exclude: str = "") -> list[str]:
        seen: set[str] = set()
        if exclude:
            seen.add(exclude.lower())

        result: list[str] = []

        for item in items:
            if item.lower() not in seen:
                seen.add(item.lower())
                result.append(item)

        return result


    def _participants_from_deps(self, sent: Span, all_names: set[str]) -> tuple[str, list[str]]:
        root_subject = ""
        affected: list[str] = []

        for token in sent:
            if token.pos_ not in ("PROPN", "NOUN"):
                continue

            name = self._resolve_entity_name(token, all_names)
            if not name:
                continue

            root_subject, affected = self._classify_dep_role(token, name, root_subject, affected)

        return root_subject, affected


    @staticmethod
    def _classify_dep_role(token: Token, name: str, root_subject: str, affected: list[str]) -> tuple[str, list[str]]:
        if token.dep_ == "nsubj":
            if token.head.dep_ == "ROOT" or token.head == token.head.head:
                root_subject = name
            else:
                affected.append(name)
        elif token.dep_ == "nsubj:pass":
            affected.append(name)
        elif token.dep_ in OBJECT_DEPS:
            affected.append(name)
        elif token.dep_ == "obl":
            has_da = any(child.dep_ == "case" and child.lemma_ in PASSIVE_AGENT_LEMMAS for child in token.children)
            if has_da and not root_subject:
                root_subject = name
            elif not has_da:
                affected.append(name)

        return root_subject, affected


    @staticmethod
    def _enrich_from_ner(sent: Span, caused_by: str, affected: list[str], assign_caused_by: bool = True) -> tuple[str, list[str]]:
        for ent in sent.ents:
            if ent.label_ not in PERSON_LABELS:
                continue
            if not caused_by and assign_caused_by:
                caused_by = ent.text
            elif caused_by and ent.text.lower() != caused_by.lower():
                affected.append(ent.text)
            elif not caused_by:
                affected.append(ent.text)

        return caused_by, affected


    def _find_sent_subject(self, sent: Span, all_names: set[str], resolver: NameResolver) -> str | None:
        for token in sent:
            if token.dep_ == "nsubj" and token.pos_ in ("PROPN", "NOUN"):
                name = self._resolve_entity_name(token, all_names)
                if name:
                    return resolver.proper_case(resolver.resolve(name))

        return None


    # ==========================================================================
    # Knowledge
    # ==========================================================================

    def _extract_knowledge(self, doc: Doc, all_names: set[str], resolver: NameResolver) -> list[ExtractedKnowledge]:
        knowledge: list[ExtractedKnowledge] = []
        for sent in doc.sents:
            sent_lower = sent.text.lower()
            ktype = next((t for pattern, t in KNOW_PATTERNS if re.search(pattern, sent_lower)), None)
            if not ktype:
                continue

            character_name = self._find_knowledge_holder(sent, all_names)
            if not character_name:
                continue

            character_name = resolver.resolve(character_name)
            subject_name = self._find_knowledge_subject(sent, character_name, all_names) or self._extract_clause_subject(sent)
            if not subject_name:
                continue

            subject_name = resolver.resolve(subject_name)
            if character_name.lower() == subject_name.lower():
                continue

            knowledge.append(ExtractedKnowledge(
                character_name=character_name,
                subject_name=subject_name,
                knowledge_type=ktype,
                details=sent.text.strip()[:200],
            ))

        return knowledge


    def _find_knowledge_holder(self, sent: Span, all_names: set[str]) -> str | None:
        for token in sent:
            if token.dep_ in SUBJECT_DEPS and token.head.pos_ == "VERB":
                name = self._resolve_entity_name(token, all_names)
                if name:
                    return name

        for ent in sent.ents:
            if ent.label_ in KNOWLEDGE_HOLDER_LABELS:
                return ent.text

        return None


    @staticmethod
    def _find_knowledge_subject(sent: Span, holder_name: str, all_names: set[str]) -> str | None:
        for ent in sent.ents:
            if ent.label_ in KNOWLEDGE_SUBJECT_LABELS and ent.text.lower() != holder_name.lower():
                return ent.text
        
        sent_lower = sent.text.lower()
        
        for name in all_names:
            if name in sent_lower and name != holder_name.lower():
                return name

        return None


    @staticmethod
    def _extract_clause_subject(sent: Span) -> str | None:
        for token in sent:
            if token.dep_ != "ROOT" or token.pos_ != "VERB":
                continue

            child = next((c for c in token.children if c.dep_ in ("ccomp", "xcomp")), None)
            if child is None:
                continue

            clause = " ".join(t.text for t in child.subtree)
            if len(clause) > 3:
                return clause[:80]

        return None


    # ==========================================================================
    # Facts
    # ==========================================================================

    def _extract_facts(self, doc: Doc) -> list[str]:
        scored_facts: list[tuple[int, str]] = []
        for sent in doc.sents:
            text = sent.text.strip()
            if len(text) < FACT_MIN_LENGTH or len(text) > FACT_MAX_LENGTH:
                continue

            score = self._compute_fact_score(sent)
            if score >= FACT_MIN_SCORE:
                scored_facts.append((score, text))

        scored_facts.sort(key=lambda x: (x[0], len(x[1])), reverse=True)

        return [text for _, text in scored_facts[:FACT_MAX_RESULTS]]


    @staticmethod
    def _compute_fact_score(sent: Span) -> int:
        score = 0
        has_adj = any(t.pos_ == "ADJ" for t in sent)
        has_location = any(e.label_ in ("LOC", "GPE", "FAC") for e in sent.ents)
        has_person = any(e.label_ in PERSON_LABELS for e in sent.ents)
        has_temporal = (
            any(e.label_ in ("DATE", "TIME") for e in sent.ents)
            or any(t.lemma_ in TEMPORAL_LEMMAS for t in sent)
        )
        has_quantity = any(e.label_ in ("CARDINAL", "QUANTITY", "PERCENT") for e in sent.ents)
        has_description_verb = any(
            t.lemma_ in DESCRIPTION_VERB_LEMMAS for t in sent if t.pos_ in ("VERB", "AUX")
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
            score += 2
        if has_description_verb and not ExtractorAgent._has_strong_action_verb(sent):
            score += 1

        return score


    @staticmethod
    def _has_strong_action_verb(sent: Span) -> bool:
        return any(t.lemma_ in ACTION_LEMMAS for t in sent if t.pos_ == "VERB")
