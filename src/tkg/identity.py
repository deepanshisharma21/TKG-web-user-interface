"""Speaker identity: link each 'SpeakerN' label to a stable Person.

The PANEL line in each transcript is the source of truth. Anything that cannot be
resolved is flagged for a human, never guessed.
"""
from .models import Meeting, Person


def assign_people(meetings: list[Meeting]):
    """Fill person_id on every utterance.

    Returns (people {person_id: Person}, unresolved [(meeting_id, speaker_label)]).
    """
    people: dict[str, Person] = {}
    unresolved: set[tuple[str, str]] = set()

    for meeting in meetings:
        for utt in meeting.utterances:
            person_id = meeting.panel.get(utt.speaker_label)
            if person_id is None:
                unresolved.add((meeting.meeting_id, utt.speaker_label))
                continue
            utt.person_id = person_id
            if person_id not in people:
                people[person_id] = Person(person_id=person_id, group=meeting.department,
                                           name=meeting.names.get(person_id))
    return people, sorted(unresolved)
