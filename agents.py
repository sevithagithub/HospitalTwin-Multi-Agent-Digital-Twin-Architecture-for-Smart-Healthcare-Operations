from dataclasses import dataclass


@dataclass
class AgentResult:
    agent: str
    priority: str
    recommendation: str
    reason: str
    data_source: str = "Digital Twin / supplied public datasets"


class ICUAgent:
    def run(self, twin):
        icu = twin.get("icu", {})

        # ICU data unavailable
        if not icu.get("available", bool(icu.get("capacity"))):
            return AgentResult(
                "ICU Agent",
                "INFO",
                "ICU capacity data is unavailable for this view.",
                "The supplied HHS dataset reports occupied ICU beds but not a single comparable capacity."
            )

        utilization = float(icu.get("utilization", 0))

        # Use operational thresholds instead of displaying
        # an overly precise utilization percentage.
        if utilization >= 95:
            return AgentResult(
                "ICU Agent",
                "HIGH",
                "Prepare ICU surge capacity and escalate staffing.",
                "ICU capacity is under critical pressure."
            )

        elif utilization >= 85:
            return AgentResult(
                "ICU Agent",
                "HIGH",
                "Prepare additional ICU capacity and review staffing.",
                "ICU capacity is under high pressure."
            )

        elif utilization >= 70:
            return AgentResult(
                "ICU Agent",
                "MEDIUM",
                "Monitor ICU capacity and prepare for increased demand.",
                "ICU capacity is under moderate pressure."
            )

        else:
            return AgentResult(
                "ICU Agent",
                "LOW",
                "Continue routine ICU capacity monitoring.",
                "ICU capacity is within the normal operating range."
            )


class EmergencyAgent:
    def run(self, twin):
        beds = twin.get("beds", {})

        # Bed data unavailable
        if not beds.get("available", bool(beds.get("capacity"))):
            return AgentResult(
                "Emergency Agent",
                "INFO",
                "Bed capacity data is unavailable.",
                "No valid NHS bed-capacity snapshot is loaded."
            )

        utilization = float(beds.get("utilization", 0))

        # Operational bed-pressure thresholds
        if utilization >= 95:
            return AgentResult(
                "Emergency Agent",
                "HIGH",
                "Activate surge and triage review.",
                "Hospital bed capacity is under critical pressure."
            )

        elif utilization >= 90:
            return AgentResult(
                "Emergency Agent",
                "HIGH",
                "Prioritize discharge, transfer and surge-capacity decisions.",
                "Hospital bed capacity is under high pressure."
            )

        elif utilization >= 80:
            return AgentResult(
                "Emergency Agent",
                "MEDIUM",
                "Maintain dynamic triage readiness and monitor bed availability.",
                "Hospital bed capacity is under moderate pressure."
            )

        else:
            return AgentResult(
                "Emergency Agent",
                "LOW",
                "Continue routine emergency capacity monitoring.",
                "Hospital bed capacity is within the normal operating range."
            )


class PharmacyAgent:
    def run(self, twin):
        return AgentResult(
            "Pharmacy Agent",
            "INFO",
            "Medicine-demand intelligence is not enabled.",
            "No original medicine-demand dataset was supplied; no fabricated stock signal is used."
        )


class SchedulingAgent:
    def run(self, twin):
        return AgentResult(
            "Scheduling Agent",
            "INFO",
            "Staff-requirement intelligence is not enabled.",
            "No original staff-requirement dataset was supplied; no fabricated staffing signal is used."
        )


class AdministrationAgent:
    def run(self, results):
        high = sum(
            1 for r in results
            if r.priority == "HIGH"
        )

        medium = sum(
            1 for r in results
            if r.priority == "MEDIUM"
        )

        if high:
            return AgentResult(
                "Administration Agent",
                "HIGH",
                "Coordinate hospital-wide response to high-priority capacity pressure.",
                f"{high} operational agent(s) reported high priority."
            )

        elif medium:
            return AgentResult(
                "Administration Agent",
                "MEDIUM",
                "Monitor hospital-wide capacity and coordinate operational readiness.",
                f"{medium} operational agent(s) reported moderate capacity pressure."
            )

        else:
            return AgentResult(
                "Administration Agent",
                "LOW",
                "Continue cross-department monitoring.",
                "No high-priority operational alert is active."
            )


def run_agents(twin):
    results = [
        ICUAgent().run(twin),
        PharmacyAgent().run(twin),
        SchedulingAgent().run(twin),
        EmergencyAgent().run(twin),
    ]

    results.append(
        AdministrationAgent().run(results)
    )

    return [
        result.__dict__
        for result in results
    ]