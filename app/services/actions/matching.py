"""What the user is looking for, and where: shared by list_doctors, book_appointment and
list_branches (ARCHITECTURE.md §9).

Specialty order (first that gives an answer wins):
  1. a specialty named in this message ("cardiologists", "باطنة")
  2. symptoms in this message → symptom lexicon → else retrieval over the medical KB with
     the router's symptom-only queries → the top entry's specialties; nothing found →
     Internal Medicine as the first point of contact
  3. the session's active specialty list (one slot, the latest writer wins: a medical
     answer or an earlier action)
  4. nothing → the caller asks which specialty or symptom
Place order: a place named in this message → the remembered branch or country → none.

Doctors (ARCHITECTURE.md §9.3): no place known → ask where (never list). Two specialties
fit (cough → Pulmonology, ENT) → both groups at the place, each with its "when to choose"
hint from the lexicon, the user decides; when the words point to one ("severe cough") it is
listed first and marked recommended. Most experienced first within a branch.
"""

import re
from dataclasses import dataclass, field, replace
from typing import Literal

from app.domain.hospital import Branch, Doctor, Specialty
from app.domain.responses import SpecialtyItem
from app.domain.session import SpecialtyOrigin
from app.services.actions.common import ActionContext, doctor_items, specialty_item
from app.services.actions.places import Place
from app.services.actions.symptoms import (
    FIRST_CONTACT,
    Hints,
    fallback_specialty,
    hints_for,
    is_child,
    match_symptoms,
)
from app.services.language import dialect_to_msa, normalize_ar

MatchSource = Literal["explicit", "symptoms", "context"]
MAX_SPECIALTIES = 2
# "best / top doctor": we do not rank doctors; the list is ordered by years of experience.
_BEST = re.compile(r"\b(?:best|top|greatest)\b|احسن|افضل|اشطر|شاطر")


@dataclass(frozen=True)
class SpecialtyChoice:
    specialties: list[Specialty] = field(default_factory=list)  # primary first
    source: MatchSource | None = None
    origin: SpecialtyOrigin | None = None  # for "context": how the remembered list was chosen
    matched_condition: str | None = None  # KB entry the specialties came from
    unknown: str | None = None  # the user's specialty words that match nothing
    symptoms: str | None = None  # the user's symptom words behind a "symptoms" match
    recommended: bool = False  # the user's words point to the primary (listed first)
    hints: Hints = field(default_factory=dict)  # "when to choose" per specialty ID
    in_guide: bool = True  # False: nothing in the lexicon or KB; a fallback specialty

    @property
    def primary(self) -> Specialty | None:
        return self.specialties[0] if self.specialties else None

    @property
    def secondary(self) -> Specialty | None:
        return self.specialties[1] if len(self.specialties) > 1 else None

    @property
    def ids(self) -> list[str]:
        return [s.id for s in self.specialties]

    @property
    def from_symptoms(self) -> bool:
        return self.origin == "symptoms"


@dataclass(frozen=True)
class Located:
    place: Place | None = None
    unknown: str | None = None  # the user's words that match no place
    from_message: bool = False
    suggestion: Place | None = None  # a likely place for `unknown` ("did you mean Giza?")


@dataclass(frozen=True)
class Found:
    doctors: list[Doctor] = field(default_factory=list)  # primary specialty in the place
    place: Place | None = None
    elsewhere: list[Doctor] = field(default_factory=list)  # primary at the nearest branches
    alternative: Specialty | None = None  # second specialty, labelled, at the place
    alternative_doctors: list[Doctor] = field(default_factory=list)
    first_contact: list[Doctor] = field(default_factory=list)  # IM at the place, nothing else
    needs_location: bool = False

    @property
    def shown(self) -> list[Doctor]:
        """Every doctor in the order the user sees them (for "the second one")."""
        return [*self.doctors, *self.elsewhere, *self.alternative_doctors, *self.first_contact]


# --- specialty --------------------------------------------------------------------------


def choose_specialties(ctx: ActionContext, use_context: bool = True) -> SpecialtyChoice:
    e = ctx.entities
    if e.specialty:
        match = ctx.resolver.resolve_specialty(e.specialty).one
        if match is not None:
            return SpecialtyChoice([match], "explicit", "explicit")
        hit = match_symptoms(e.specialty)  # the router put a symptom in `specialty`
        if hit.specialty_ids:
            return _from_hit(ctx, hit, e.specialty)
        if not e.symptoms:
            return SpecialtyChoice(unknown=e.specialty)
    if e.symptoms:
        hit = match_symptoms(f"{e.symptoms} {ctx.message}")
        if hit.specialty_ids:
            return _from_hit(ctx, hit, e.symptoms)
        return _from_knowledge_base(ctx, e.symptoms)
    hit = match_symptoms(ctx.message)  # symptom words the router did not extract
    if hit.specialty_ids:
        return _from_hit(ctx, hit, " ".join(hit.terms))
    slots = ctx.session.slots
    if use_context and slots.specialty_ids:
        choice = _choice(
            ctx, slots.specialty_ids, "context", slots.specialty_origin, slots.matched_condition
        )
        return replace(choice, recommended=slots.recommended)
    return SpecialtyChoice()


def _from_hit(ctx: ActionContext, hit, words: str | None) -> SpecialtyChoice:  # noqa: ANN001
    """A symptom-lexicon match: the recommended specialty (if the words say) first."""
    ids, recommended = recommended_first(hit.specialty_ids, hit.recommended)
    return replace(
        _choice(ctx, ids, "symptoms", words=words), recommended=recommended, hints=hit.hints
    )


def recommended_first(ids: list[str], recommended: str | None) -> tuple[list[str], bool]:
    """Put the recommended specialty first; (ids, whether the first is recommended)."""
    if recommended is None or recommended not in ids:
        return ids, False
    return [recommended, *[i for i in ids if i != recommended]], True


def _choice(
    ctx: ActionContext,
    ids: list[str],
    source: MatchSource,
    origin: SpecialtyOrigin | None = None,
    condition: str | None = None,
    words: str | None = None,
) -> SpecialtyChoice:
    found = [s for i in dict.fromkeys(ids) if (s := ctx.repo.get_specialty(i))][:MAX_SPECIALTIES]
    origin = origin or ("explicit" if source == "explicit" else "symptoms")
    hints = hints_for([s.id for s in found]) if len(found) > 1 else {}
    return SpecialtyChoice(found, source, origin, condition, symptoms=words, hints=hints)


def _from_knowledge_base(ctx: ActionContext, symptoms: str) -> SpecialtyChoice:
    """Symptoms the lexicon does not know: the best KB entry's specialties (Pediatrics first
    for a child); nothing in the guide → the fallback specialty (a child → Pediatrics,
    pregnancy → Obstetrics & Gynecology, else Internal Medicine)."""
    queries = ctx.queries or [symptoms, dialect_to_msa(symptoms)]
    entries = ctx.find_conditions(queries) if ctx.find_conditions else []
    about = f"{symptoms} {ctx.message}"
    if not entries:
        choice = _choice(ctx, [fallback_specialty(about)], "symptoms", words=symptoms)
        return replace(choice, in_guide=False)
    top = entries[0]
    ids = ["PED", *top.specialty_ids] if is_child(about) else top.specialty_ids
    return _choice(ctx, ids, "symptoms", condition=top.entry_id, words=symptoms)


# --- place ------------------------------------------------------------------------------


def locate(ctx: ActionContext, use_memory: bool = True) -> Located:
    text = ctx.entities.location
    if text:
        place = ctx.places.resolve(text)
        if place is not None:
            return Located(place, None, True)
        return Located(None, text, True, ctx.places.suggest(text))
    slots = ctx.session.slots
    if use_memory and slots.branch_id:
        return Located(ctx.places.for_branch(slots.branch_id))
    if use_memory and slots.country:
        return Located(ctx.places.for_country(slots.country))
    return Located()


# --- doctors ----------------------------------------------------------------------------


def find_doctors(ctx: ActionContext, choice: SpecialtyChoice, located: Located) -> Found:
    """Doctors of each chosen specialty in the place (the user decides between them).

    No place known (named now or remembered) → `needs_location`: the caller asks, never
    lists. The primary missing at the place → its nearest doctors (same country when it has
    any); the second specialty's group at the place is always shown; Internal Medicine there
    when the request came from symptoms and the place has neither.
    """
    place, primary = located.place, choice.primary
    if place is None or primary is None:
        return Found(needs_location=True)
    doctors = _doctors(ctx, place.branches, primary)
    elsewhere = [] if doctors else _nearest(ctx, place, primary)
    secondary = choice.secondary
    alternative_doctors: list[Doctor] = []
    if secondary is not None:
        alternative_doctors = _doctors(ctx, place.branches, secondary)
    first_contact: list[Doctor] = []
    if not doctors and not alternative_doctors and choice.from_symptoms:
        im = ctx.repo.get_specialty(FIRST_CONTACT)
        if im is not None and primary.id != FIRST_CONTACT:
            first_contact = _doctors(ctx, place.branches, im)
    return Found(
        doctors,
        place,
        elsewhere,
        secondary if alternative_doctors else None,
        alternative_doctors,
        first_contact,
    )


def _nearest(ctx: ActionContext, place: Place, specialty: Specialty) -> list[Doctor]:
    """The specialty in other branches: the same country when it has any, else everywhere."""
    in_scope = {b.id for b in place.branches}
    others = [b for b in ctx.repo.list_branches() if b.id not in in_scope]
    same_country = _doctors(ctx, [b for b in others if b.country_en == place.country_en], specialty)
    return same_country or _doctors(ctx, others, specialty)


def _doctors(ctx: ActionContext, branches: list[Branch], specialty: Specialty) -> list[Doctor]:
    """Grouped by branch (dataset order), the most experienced first within a branch."""
    return [
        d
        for b in branches
        if ctx.repo.branch_offers(b.id, specialty.id)
        for d in sorted(
            ctx.repo.list_doctors(branch_id=b.id, specialty_id=specialty.id),
            key=lambda d: -d.years_experience,
        )
    ]


def wants_best(message: str) -> bool:
    """ "Who is the best doctor?": answered with doctors ordered by experience, not a ranking."""
    return bool(_BEST.search(normalize_ar(message.lower())))


def branches_for(ctx: ActionContext, choice: SpecialtyChoice, place: Place | None) -> list[Branch]:
    """Branches in the place that offer at least one chosen specialty (all, when none)."""
    branches = place.branches if place else ctx.repo.list_branches()
    if not choice.specialties:
        return branches
    return [b for b in branches if any(ctx.repo.branch_offers(b.id, sid) for sid in choice.ids)]


# --- response fields --------------------------------------------------------------------


def specialty_fields(s: Specialty | None) -> dict:
    return {"specialty_id": s.id, "specialty": s.name_en, "specialty_ar": s.name_ar} if s else {}


def branch_fields(b: Branch | None) -> dict:
    return {"branch_id": b.id, "branch": b.city_en, "branch_ar": b.city_ar} if b else {}


def choice_item(choice: SpecialtyChoice, s: Specialty) -> SpecialtyItem:
    """A chosen specialty with its "when to choose" hint, and whether it is recommended."""
    item = specialty_item(s)
    hint = choice.hints.get(s.id)
    if hint:
        item = item.model_copy(update={"hint": hint["en"], "hint_ar": hint["ar"]})
    if choice.recommended and s.id == choice.ids[0] and len(choice.specialties) > 1:
        item = item.model_copy(update={"recommended": True})
    return item


def match_fields(choice: SpecialtyChoice, place: Place | None, show_place: bool = False) -> dict:
    """Structured fields that let a client explain the result (no free text).

    A plain request ("cardiologists at the Riyadh branch") gets none of them, so the brief's
    sample responses keep their shape.
    """
    out: dict = {}
    if choice.specialties and (len(choice.specialties) > 1 or choice.source != "explicit"):
        out["specialties"] = [choice_item(choice, s) for s in choice.specialties]
        out["match_source"] = choice.source
        if choice.source == "symptoms" and choice.symptoms:
            out["symptoms"] = choice.symptoms
    if choice.matched_condition:
        out["matched_condition"] = choice.matched_condition
    if place is not None and (show_place or place.kind != "branch"):
        out |= {
            "location_scope": place.scope,
            "requested_location": place.requested,
            "country": place.country_en,
            "country_ar": place.country_ar,
        }
        if place.no_branch_in_city:
            out |= {"no_branch_in_city": True, "city": place.city_en, "city_ar": place.city_ar}
    return out


def found_fields(ctx: ActionContext, choice: SpecialtyChoice, found: Found) -> dict:
    """Response fields of a doctor search (all but `doctors`, whose field differs by action).

    The primary missing at the place → status `not_available_here`.
    """
    place = found.place
    out: dict = {
        **specialty_fields(choice.primary),
        **branch_fields(place.branch if place else None),
        **match_fields(choice, place, show_place=not found.doctors),
        "available_doctors": doctor_items(found.elsewhere, ctx.repo),
        "alternative_specialty": (
            choice_item(choice, found.alternative) if found.alternative else None
        ),
        "alternative_doctors": doctor_items(found.alternative_doctors, ctx.repo),
        "first_contact_doctors": doctor_items(found.first_contact, ctx.repo),
    }
    if wants_best(ctx.message):
        out["sorted_by"] = "years_experience"
    if not found.doctors:
        out["status"] = "not_available_here"
    return out


def slot_updates(choice: SpecialtyChoice, located: Located) -> dict:
    """Session slots after this request: new values overwrite the old ones."""
    out: dict = {}
    if choice.source in ("explicit", "symptoms"):
        out |= {
            "specialty_ids": choice.ids,
            "specialty_origin": choice.origin,
            "matched_condition": choice.matched_condition,
            "recommended": choice.recommended,
        }
    place = located.place
    if located.from_message and place is not None:
        if place.scope == "branch":
            out |= {"branch_id": place.branches[0].id, "country": None}
        else:
            out |= {"country": place.country_en, "branch_id": None}
    return out
