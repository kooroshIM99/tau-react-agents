"""Deterministic preflight checks for high-risk airline tool calls."""

import json
from dataclasses import dataclass, field
from typing import Any, Optional

from tau2.data_model.message import (
    APICompatibleMessage,
    AssistantMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

AIRLINE_TOOL_MARKERS = {
    "book_reservation",
    "search_direct_flight",
    "search_onestop_flight",
    "update_reservation_baggages",
    "update_reservation_flights",
}

BAG_ALLOWANCE_PER_PASSENGER = {
    "regular": {"basic_economy": 0, "economy": 1, "business": 2},
    "silver": {"basic_economy": 1, "economy": 2, "business": 3},
    "gold": {"basic_economy": 2, "economy": 3, "business": 4},
}


@dataclass
class FlightSearch:
    """One normalized flight-search observation."""

    origin: str
    destination: str
    date: str
    itineraries: list[list[dict[str, Any]]]


@dataclass
class AirlineContext:
    """Facts derived only from recorded tool observations."""

    users: dict[str, dict[str, Any]] = field(default_factory=dict)
    reservations: dict[str, dict[str, Any]] = field(default_factory=dict)
    flights: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    searches: list[FlightSearch] = field(default_factory=list)


class AirlineGuardrails:
    """Add deterministic calculations and reject inconsistent write requests."""

    @classmethod
    def supports(cls, tool_names: set[str]) -> bool:
        """Return whether the supplied environment is the airline tool bundle."""

        return AIRLINE_TOOL_MARKERS.issubset(tool_names)

    def build_context(
        self,
        messages: list[APICompatibleMessage],
    ) -> tuple[AirlineContext, dict[str, str]]:
        """Rebuild facts and deterministic observation notes from message history."""

        context = AirlineContext()
        calls: dict[str, ToolCall] = {}
        notes: dict[str, str] = {}
        for message in messages:
            if isinstance(message, AssistantMessage):
                for call in message.tool_calls or []:
                    calls[call.id] = call
                continue
            if not isinstance(message, ToolMessage) or message.error:
                continue
            call = calls.get(message.id)
            if call is None:
                continue
            result = self._parse_result(message.content)
            if result is None:
                continue
            note = self._observe(context, call, result)
            if note:
                notes[message.id] = note
        return context, notes

    def validate(
        self,
        tool_calls: list[dict[str, Any]],
        context: AirlineContext,
        messages: list[APICompatibleMessage],
    ) -> Optional[str]:
        """Return a correction message for an unsafe or inconsistent write."""

        if not tool_calls:
            return None
        call = tool_calls[0]
        name = call["name"]
        arguments = call["args"]

        if name in {"book_reservation", "update_reservation_flights"}:
            issue = self._validate_itinerary(name, arguments, context)
            if issue:
                return issue

        if name in {"book_reservation", "update_reservation_baggages"}:
            issue = self._validate_baggage(name, arguments, context)
            if issue:
                return issue

        if name == "update_reservation_flights" and self._asks_for_cheapest(messages):
            issue = self._validate_cheapest(arguments, context)
            if issue:
                return issue
        return None

    @staticmethod
    def _parse_result(content: Optional[str]) -> Any:
        if not content:
            return None
        try:
            return json.loads(content)
        except (TypeError, json.JSONDecodeError):
            return None

    def _observe(
        self,
        context: AirlineContext,
        call: ToolCall,
        result: Any,
    ) -> Optional[str]:
        if call.name == "get_user_details" and isinstance(result, dict):
            user_id = result.get("user_id")
            if user_id:
                context.users[user_id] = result
            return self._user_baggage_note(result)

        if call.name in {
            "get_reservation_details",
            "book_reservation",
            "update_reservation_baggages",
            "update_reservation_flights",
            "update_reservation_passengers",
        } and isinstance(result, dict):
            reservation_id = result.get("reservation_id")
            if reservation_id:
                context.reservations[reservation_id] = result
            self._remember_reservation_flights(context, result)
            return self._reservation_baggage_note(context, result)

        if call.name in {"search_direct_flight", "search_onestop_flight"}:
            itineraries = self._normalize_itineraries(call, result)
            if not itineraries:
                return None
            search = FlightSearch(
                origin=call.arguments["origin"],
                destination=call.arguments["destination"],
                date=call.arguments["date"],
                itineraries=itineraries,
            )
            context.searches.append(search)
            for itinerary in itineraries:
                for flight in itinerary:
                    date = flight.get("date") or search.date
                    context.flights[(flight["flight_number"], date)] = {
                        **flight,
                        "date": date,
                    }
            return self._ranking_note(search)
        return None

    @staticmethod
    def _normalize_itineraries(
        call: ToolCall,
        result: Any,
    ) -> list[list[dict[str, Any]]]:
        if not isinstance(result, list) or not result:
            return []
        if call.name == "search_direct_flight":
            return [[flight] for flight in result if isinstance(flight, dict)]
        return [
            itinerary
            for itinerary in result
            if isinstance(itinerary, list)
            and itinerary
            and all(isinstance(flight, dict) for flight in itinerary)
        ]

    @staticmethod
    def _remember_reservation_flights(
        context: AirlineContext,
        reservation: dict[str, Any],
    ) -> None:
        for flight in reservation.get("flights") or []:
            if flight.get("flight_number") and flight.get("date"):
                context.flights[(flight["flight_number"], flight["date"])] = flight

    @staticmethod
    def _allowance(membership: str, cabin: str, passenger_count: int) -> int:
        per_passenger = BAG_ALLOWANCE_PER_PASSENGER.get(membership, {}).get(cabin)
        return (per_passenger or 0) * passenger_count

    def _user_baggage_note(self, user: dict[str, Any]) -> Optional[str]:
        membership = user.get("membership")
        allowances = BAG_ALLOWANCE_PER_PASSENGER.get(membership)
        if allowances is None:
            return None
        return (
            "Deterministic baggage allowance per passenger for membership "
            f"{membership}: basic_economy={allowances['basic_economy']}, "
            f"economy={allowances['economy']}, business={allowances['business']}."
        )

    def _reservation_baggage_note(
        self,
        context: AirlineContext,
        reservation: dict[str, Any],
    ) -> Optional[str]:
        user = context.users.get(reservation.get("user_id"))
        if user is None:
            return None
        membership = user.get("membership")
        passengers = len(reservation.get("passengers") or [])
        if membership not in BAG_ALLOWANCE_PER_PASSENGER or not passengers:
            return None
        totals = {
            cabin: self._allowance(membership, cabin, passengers)
            for cabin in ("basic_economy", "economy", "business")
        }
        return (
            f"Deterministic free-baggage totals for {passengers} passenger(s) "
            f"with {membership} membership: basic_economy={totals['basic_economy']}, "
            f"economy={totals['economy']}, business={totals['business']}. "
            "Use the allowance for the cabin after all requested cabin changes."
        )

    @staticmethod
    def _ranking_note(search: FlightSearch) -> str:
        lines = [
            "Deterministic price ranking for the exact query "
            f"{search.origin}->{search.destination} on {search.date}:"
        ]
        for cabin in ("basic_economy", "economy", "business"):
            ranked = []
            for itinerary in search.itineraries:
                prices = [flight.get("prices", {}).get(cabin) for flight in itinerary]
                seats = [
                    flight.get("available_seats", {}).get(cabin, 0)
                    for flight in itinerary
                ]
                if any(price is None for price in prices) or any(
                    seat < 1 for seat in seats
                ):
                    continue
                names = "+".join(flight["flight_number"] for flight in itinerary)
                ranked.append((sum(prices), names))
            ranked.sort(key=lambda item: (item[0], item[1]))
            choices = ", ".join(f"{names}=${price}" for price, names in ranked[:5])
            lines.append(f"{cabin}: {choices or 'no available itinerary'}")
        return "\n".join(lines)

    def _validate_baggage(
        self,
        name: str,
        arguments: dict[str, Any],
        context: AirlineContext,
    ) -> Optional[str]:
        if name == "book_reservation":
            user = context.users.get(arguments.get("user_id"))
            cabin = arguments.get("cabin")
            passenger_count = len(arguments.get("passengers") or [])
        else:
            reservation = context.reservations.get(arguments.get("reservation_id"))
            if reservation is None:
                return None
            user = context.users.get(reservation.get("user_id"))
            cabin = reservation.get("cabin")
            passenger_count = len(reservation.get("passengers") or [])
        if user is None or cabin is None or not passenger_count:
            return None
        membership = user.get("membership")
        if membership not in BAG_ALLOWANCE_PER_PASSENGER:
            return None
        total = arguments.get("total_baggages")
        proposed_nonfree = arguments.get("nonfree_baggages")
        if not isinstance(total, int) or not isinstance(proposed_nonfree, int):
            return None
        free = self._allowance(membership, cabin, passenger_count)
        expected_nonfree = max(total - free, 0)
        if proposed_nonfree == expected_nonfree:
            return None
        return (
            "Baggage calculation is inconsistent with observed account data. "
            f"For membership={membership}, cabin={cabin}, passengers={passenger_count}, "
            f"and total_baggages={total}, free_allowance={free} and "
            f"nonfree_baggages must be {expected_nonfree}, not {proposed_nonfree}. "
            "Recalculate any charge and obtain confirmation for corrected details "
            "before issuing the write."
        )

    def _validate_itinerary(
        self,
        name: str,
        arguments: dict[str, Any],
        context: AirlineContext,
    ) -> Optional[str]:
        if name == "book_reservation":
            origin = arguments.get("origin")
            destination = arguments.get("destination")
            flight_type = arguments.get("flight_type")
        else:
            reservation = context.reservations.get(arguments.get("reservation_id"))
            if reservation is None:
                return None
            origin = reservation.get("origin")
            destination = reservation.get("destination")
            flight_type = reservation.get("flight_type")
        requested = arguments.get("flights") or []
        observed = []
        for item in requested:
            flight = context.flights.get((item.get("flight_number"), item.get("date")))
            if flight is None:
                return None
            observed.append(flight)
        if not observed or not origin or not destination:
            return None

        current = origin
        reached_destination = False
        for flight in observed:
            if flight.get("origin") != current:
                return (
                    "Itinerary continuity check failed. After reaching "
                    f"{current}, flight {flight.get('flight_number')} starts at "
                    f"{flight.get('origin')}. Search the missing direction/leg before "
                    "issuing the write. For a round trip, return searches must reverse "
                    "origin and destination."
                )
            current = flight.get("destination")
            reached_destination = reached_destination or current == destination

        expected_end = origin if flight_type == "round_trip" else destination
        if current == expected_end and (
            flight_type != "round_trip" or reached_destination
        ):
            return None
        return (
            f"Itinerary continuity check failed: trip_type={flight_type}, starts at "
            f"{origin}, must visit {destination}, and must end at {expected_end}; "
            f"the proposed itinerary ends at {current}. Search the missing leg or "
            "reverse direction before issuing the write."
        )

    @staticmethod
    def _asks_for_cheapest(messages: list[APICompatibleMessage]) -> bool:
        phrases = ("cheapest", "lowest price", "least expensive", "minimum price")
        return any(
            isinstance(message, UserMessage)
            and any(phrase in (message.content or "").lower() for phrase in phrases)
            for message in messages
        )

    def _validate_cheapest(
        self,
        arguments: dict[str, Any],
        context: AirlineContext,
    ) -> Optional[str]:
        reservation = context.reservations.get(arguments.get("reservation_id"))
        requested = arguments.get("flights") or []
        cabin = arguments.get("cabin")
        if reservation is None or not requested or cabin is None:
            return None
        date = requested[0].get("date")
        candidates = [
            search
            for search in context.searches
            if search.origin == reservation.get("origin")
            and search.destination == reservation.get("destination")
            and search.date == date
        ]
        ranked: list[tuple[int, tuple[str, ...]]] = []
        for search in candidates:
            for itinerary in search.itineraries:
                prices = [flight.get("prices", {}).get(cabin) for flight in itinerary]
                seats = [
                    flight.get("available_seats", {}).get(cabin, 0)
                    for flight in itinerary
                ]
                if any(price is None for price in prices) or any(
                    seat < 1 for seat in seats
                ):
                    continue
                ranked.append(
                    (
                        sum(prices),
                        tuple(flight["flight_number"] for flight in itinerary),
                    )
                )
        if not ranked:
            return None
        ranked.sort()
        best_price, best_names = ranked[0]
        selected_names = tuple(item.get("flight_number") for item in requested)
        selected = next(
            (price for price, names in ranked if names == selected_names), None
        )
        if selected is None or selected <= best_price:
            return None
        return (
            "Cheapest-option check failed for the observed search results. "
            f"The proposed itinerary {'+'.join(selected_names)} costs ${selected} in "
            f"{cabin}, while {'+'.join(best_names)} costs ${best_price}. Use the "
            "deterministically cheapest available itinerary unless the user chooses "
            "another option."
        )
