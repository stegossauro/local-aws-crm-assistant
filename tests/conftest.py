"""Shared fixtures.

The synthetic dataset deliberately mirrors the traps in the real one -- an
ambiguous name pair straddling the customer/lead boundary, a casing mismatch,
and an unrecognisable file -- so the tests prove behaviour rather than just
exercising code paths.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """A miniature dataset laid out in deliberately awkward directories."""
    root = tmp_path / "data"

    # Nested, misspelled, and space-containing directory names, matching the
    # real delivery. Classification must not depend on any of them.
    crm = root / "crm_records"
    weird = root / "documets" / "documents 2" / "policies"
    for directory in (crm, weird, root / "sales" / "meeting_notes", root / "emails"):
        directory.mkdir(parents=True)

    (crm / "customers.csv").write_text(
        "customer_id,company_name,industry,country,contact_name,contact_email,phone,"
        "company_size,current_status,plan_interest,lead_source,created_at,assigned_sales_rep\n"
        "CUST-001,Apex Legal Advisors,Legal,UAE,Ahmed Khan,ahmed@apex.ae,+971-50-410-1001,"
        "55,Lead,CRM,Website,2025-01-12,Sara\n"
        "CUST-002,SilverLine Auto Parts,Automotive,UAE,Lina Noor,lina@silverline.ae,"
        "+971-50-410-1002,120,Qualified Lead,CRM,Referral,2025-01-18,Omar\n",
        encoding="utf-8",
    )
    (crm / "leads.csv").write_text(
        "lead_id,company_name,contact_name,email,interest_area,budget_range,urgency,"
        "lead_source,status,notes\n"
        "LEAD-001,Apex Legal Consultants,Zain Haddad,zain@apexc.com,CRM,Below 5k,High,"
        "Website,Nurturing,Wants a demo.\n"
        "LEAD-002,Silverline Insurance,Hassan Faris,hassan@sli.com,AI chatbot,20k-50k,"
        "Medium,Website,Proposal Sent,Arabic support.\n",
        encoding="utf-8",
    )
    (crm / "tickets.csv").write_text(
        "ticket_id,customer_id,company_name,issue_type,priority,subject,description,"
        "status,created_at,assigned_to,resolution_note\n"
        "TKT-001,CUST-001,Apex Legal Advisors,Billing,Critical,Invoice mismatch,"
        "Seat count wrong.,Open,2025-05-06 09:43,Omar,-\n"
        "TKT-002,CUST-002,SilverLine Auto Parts,Email delivery,Low,No emails,"
        "SMTP unstable.,Resolved,2025-04-19 08:35,Dana,Fixed relay.\n",
        encoding="utf-8",
    )
    (crm / "sales_notes.csv").write_text(
        "note_id,customer_id,company_name,sales_rep,meeting_date,note_text\n"
        "NOTE-001,CUST-001,Apex Legal Advisors,Khalid,2025-03-11 09:49,Asked about pricing.\n",
        encoding="utf-8",
    )

    (root / "emails" / "threads.json").write_text(
        json.dumps(
            [
                {
                    "thread_id": "THREAD-001",
                    "customer_id": "CUST-001",
                    "company_name": "Apex Legal Advisors",
                    "subject": "Onboarding questions",
                    "messages": [
                        {
                            "from_name": "Ahmed Khan",
                            "from_email": "ahmed@apex.ae",
                            "to_name": "Khalid",
                            "to_email": "khalid@otech.one",
                            "timestamp": "2025-04-27 11:00",
                            "body": "What is the rollout timeline?",
                        },
                        {
                            "from_name": "Khalid",
                            "from_email": "khalid@otech.one",
                            "to_name": "Ahmed Khan",
                            "to_email": "ahmed@apex.ae",
                            "timestamp": "2025-04-27 16:00",
                            "body": "Typically three weeks.",
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )

    (root / "sales" / "meeting_notes" / "meeting_note_01.txt").write_text(
        "Client: Apex Legal Advisors\n"
        "Customer ID: CUST-001\n"
        "Date: 2025-04-01 11:30\n"
        "Industry: Legal\n"
        "Country: UAE\n"
        "Attendees: Sara, Client Contact\n"
        "\n"
        "Meeting Summary:\n"
        "- Discussed branch-level permissions.\n"
        "- Main concern: data hosting needs legal review\n"
        "\n"
        "Next Steps:\n"
        "- Arrange pilot scope discussion\n",
        encoding="utf-8",
    )

    (weird / "support_sla.txt").write_text(
        "Support SLA Policy\n"
        "\n"
        "Overview:\n"
        "This document defines the SLA for technical support.\n"
        "\n"
        "Response Time Targets:\n"
        "Critical Issues:\n"
        "- First response within 2 hours\n"
        "- Resolution target within 24 hours\n",
        encoding="utf-8",
    )
    (weird / "general_faq.txt").write_text(
        "General FAQ\n"
        "\n"
        "Q: How long does implementation take?\n"
        "A: Between two and four weeks.\n"
        "\n"
        "Q: Do customers receive onboarding support?\n"
        "A: Yes, including training sessions.\n",
        encoding="utf-8",
    )

    # Unrecognisable but well-formed CSV: must not crash the run.
    (root / "mystery.csv").write_text("alpha,beta\n1,2\n", encoding="utf-8")

    return root
