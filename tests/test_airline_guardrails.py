import json

from tau2.agent.airline_guardrails import (
    AirlineContext,
    AirlineGuardrails,
    FlightSearch,
)
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage


def test_search_observation_gets_deterministic_price_ranking():
    guardrails = AirlineGuardrails()
    call = ToolCall(
        id="search-1",
        name="search_onestop_flight",
        arguments={"origin": "ATL", "destination": "PHL", "date": "2024-05-24"},
    )
    results = [
        [
            _flight("HAT227", "ATL", "ORD", economy=112),
            _flight("HAT139", "ORD", "PHL", economy=104),
        ],
        [
            _flight("HAT110", "ATL", "LGA", economy=105),
            _flight("HAT172", "LGA", "PHL", economy=102),
        ],
    ]

    _, notes = guardrails.build_context(
        [
            AssistantMessage(role="assistant", tool_calls=[call]),
            ToolMessage(id="search-1", role="tool", content=json.dumps(results)),
        ]
    )

    note = notes["search-1"]
    assert "HAT110+HAT172=$207" in note
    assert note.index("HAT110+HAT172=$207") < note.index("HAT227+HAT139=$216")


def test_baggage_guard_uses_membership_and_post_change_cabin():
    guardrails = AirlineGuardrails()
    context = AirlineContext(
        users={"omar": {"user_id": "omar", "membership": "gold"}},
        reservations={
            "FQ8APE": {
                "reservation_id": "FQ8APE",
                "user_id": "omar",
                "cabin": "economy",
                "passengers": [{"first_name": "Omar"}],
            }
        },
    )
    wrong_call = _lc_call(
        "update_reservation_baggages",
        {
            "reservation_id": "FQ8APE",
            "total_baggages": 3,
            "nonfree_baggages": 1,
            "payment_id": "gift-card",
        },
    )
    correct_call = _lc_call(
        "update_reservation_baggages",
        {
            "reservation_id": "FQ8APE",
            "total_baggages": 3,
            "nonfree_baggages": 0,
            "payment_id": "gift-card",
        },
    )

    issue = guardrails.validate([wrong_call], context, [])

    assert "free_allowance=3" in issue
    assert "must be 0, not 1" in issue
    assert guardrails.validate([correct_call], context, []) is None


def test_round_trip_guard_requires_reversed_return_direction():
    guardrails = AirlineGuardrails()
    context = AirlineContext(
        users={"mia": {"user_id": "mia", "membership": "silver"}},
        flights={
            ("HAT069", "2024-05-20"): {
                "flight_number": "HAT069",
                "origin": "JFK",
                "destination": "SEA",
            },
            ("HAT069", "2024-05-25"): {
                "flight_number": "HAT069",
                "origin": "JFK",
                "destination": "SEA",
            },
            ("HAT276", "2024-05-25"): {
                "flight_number": "HAT276",
                "origin": "SEA",
                "destination": "JFK",
            },
        },
    )
    common = {
        "user_id": "mia",
        "origin": "JFK",
        "destination": "SEA",
        "flight_type": "round_trip",
        "cabin": "basic_economy",
        "passengers": [{"first_name": "Mia"}],
        "total_baggages": 1,
        "nonfree_baggages": 0,
    }
    wrong = _lc_call(
        "book_reservation",
        {
            **common,
            "flights": [
                {"flight_number": "HAT069", "date": "2024-05-20"},
                {"flight_number": "HAT069", "date": "2024-05-25"},
            ],
        },
    )
    correct = _lc_call(
        "book_reservation",
        {
            **common,
            "flights": [
                {"flight_number": "HAT069", "date": "2024-05-20"},
                {"flight_number": "HAT276", "date": "2024-05-25"},
            ],
        },
    )

    issue = guardrails.validate([wrong], context, [])

    assert "return searches must reverse" in issue
    assert guardrails.validate([correct], context, []) is None


def test_cheapest_guard_rejects_more_expensive_observed_itinerary():
    guardrails = AirlineGuardrails()
    cheap = [
        _flight("HAT110", "ATL", "LGA", economy=105),
        _flight("HAT172", "LGA", "PHL", economy=102),
    ]
    expensive = [
        _flight("HAT227", "ATL", "ORD", economy=112),
        _flight("HAT139", "ORD", "PHL", economy=104),
    ]
    context = AirlineContext(
        reservations={
            "M05KNL": {
                "reservation_id": "M05KNL",
                "origin": "ATL",
                "destination": "PHL",
                "flight_type": "one_way",
            }
        },
        flights={
            (flight["flight_number"], "2024-05-24"): {
                **flight,
                "date": "2024-05-24",
            }
            for flight in [*cheap, *expensive]
        },
        searches=[
            FlightSearch(
                origin="ATL",
                destination="PHL",
                date="2024-05-24",
                itineraries=[expensive, cheap],
            )
        ],
    )
    call = _lc_call(
        "update_reservation_flights",
        {
            "reservation_id": "M05KNL",
            "cabin": "economy",
            "flights": [
                {"flight_number": "HAT227", "date": "2024-05-24"},
                {"flight_number": "HAT139", "date": "2024-05-24"},
            ],
            "payment_id": "gift-card",
        },
    )

    issue = guardrails.validate(
        [call],
        context,
        [UserMessage(role="user", content="Please choose the cheapest flight.")],
    )

    assert "HAT227+HAT139 costs $216" in issue
    assert "HAT110+HAT172 costs $207" in issue


def _flight(number: str, origin: str, destination: str, economy: int) -> dict:
    return {
        "flight_number": number,
        "origin": origin,
        "destination": destination,
        "available_seats": {
            "basic_economy": 1,
            "economy": 1,
            "business": 1,
        },
        "prices": {
            "basic_economy": economy - 20,
            "economy": economy,
            "business": economy + 200,
        },
    }


def _lc_call(name: str, arguments: dict) -> dict:
    return {"name": name, "args": arguments, "id": "call-1", "type": "tool_call"}
