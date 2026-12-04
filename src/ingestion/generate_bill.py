
import os
import json
import random
import pandas as pd

from src.config import (
    RAW_DIR,
    PROCESSED_DIR,
    PDF_PATH,
    BILLS_JSON_PATH,
    BILLS_CSV_PATH,
    PARENT_ID,
    BILLING_PERIOD,
    LOCATIONS,
)

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)

# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

random.seed(42)

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# reportlab expects string paths
PDF_PATH = str(PDF_PATH)
JSON_PATH = str(BILLS_JSON_PATH)
CSV_PATH = str(BILLS_CSV_PATH)


# --------------------------------------------------
# 2. GENERATE SYNTHETIC CHILD ACCOUNTS
# --------------------------------------------------

def generate_child_accounts(number_of_accounts=100):

    accounts = []

    locations = LOCATIONS

    for i in range(1, number_of_accounts + 1):

        previous_reading = random.randint(10000, 50000)

        total_units = random.randint(500, 5000)

        peak_units = int(total_units * 0.60)
        off_peak_units = total_units - peak_units

        current_reading = previous_reading + total_units

        peak_rate = 10.0
        off_peak_rate = 6.0
        fuel_rate = 1.2

        peak_charges = peak_units * peak_rate
        off_peak_charges = off_peak_units * off_peak_rate

        energy_charges = peak_charges + off_peak_charges

        fuel_charges = total_units * fuel_rate

        fixed_charges = 250.0
        regulatory_fees = 100.0

        subtotal = (
            energy_charges
            + fuel_charges
            + fixed_charges
            + regulatory_fees
        )

        tax = round(subtotal * 0.05, 2)

        total_amount = round(subtotal + tax, 2)

        account = {
            "parent_account_id": PARENT_ID,
            "child_account_id": f"CHILD-{i:03d}",
            "location": locations[(i - 1) % len(locations)],
            "billing_period": BILLING_PERIOD,
            "previous_reading": previous_reading,
            "current_reading": current_reading,
            "total_units": total_units,
            "peak_units": peak_units,
            "off_peak_units": off_peak_units,
            "peak_rate": peak_rate,
            "off_peak_rate": off_peak_rate,
            "peak_charges": round(peak_charges, 2),
            "off_peak_charges": round(off_peak_charges, 2),
            "energy_charges": round(energy_charges, 2),
            "fuel_charges": round(fuel_charges, 2),
            "fixed_charges": fixed_charges,
            "regulatory_fees": regulatory_fees,
            "tax": tax,
            "total_amount": total_amount
        }

        accounts.append(account)

    return accounts


# --------------------------------------------------
# 3. CREATE PARENT ACCOUNT SUMMARY
# --------------------------------------------------

def generate_parent_summary(accounts):

    return {
        "parent_account_id": PARENT_ID,
        "billing_period": BILLING_PERIOD,
        "number_of_child_accounts": len(accounts),
        "total_units": sum(
            account["total_units"] for account in accounts
        ),
        "consolidated_amount": round(
            sum(account["total_amount"] for account in accounts),
            2
        )
    }


# --------------------------------------------------
# 4. PDF STYLES
# --------------------------------------------------

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "CustomTitle",
    parent=styles["Title"],
    fontSize=19,
    alignment=TA_CENTER,
    spaceAfter=20
)

heading_style = ParagraphStyle(
    "CustomHeading",
    parent=styles["Heading2"],
    fontSize=12,
    spaceBefore=8,
    spaceAfter=8
)

normal_style = styles["Normal"]


# --------------------------------------------------
# 5. CREATE PDF TABLE HELPER
# --------------------------------------------------

def create_table(data, widths):

    table = Table(
        data,
        colWidths=widths,
        repeatRows=1
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#23476A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#EEF3F7")])
    ]))

    return table


# --------------------------------------------------
# 6. GENERATE MULTI-PAGE PDF
# --------------------------------------------------

def generate_pdf(accounts, parent_summary):

    document = SimpleDocTemplate(
        PDF_PATH,
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm
    )

    story = []

    # PAGE 1: COVER

    story.append(Spacer(1, 45 * mm))

    story.append(Paragraph(
        "ENTERPRISE UTILITY SUMMARY BILL",
        title_style
    ))

    story.append(Spacer(1, 15 * mm))

    story.append(Paragraph(
        f"Parent Account: {PARENT_ID}",
        heading_style
    ))

    story.append(Paragraph(
        f"Billing Period: {BILLING_PERIOD}",
        normal_style
    ))

    story.append(Paragraph(
        "Document Type: Consolidated Electricity Invoice",
        normal_style
    ))

    story.append(Paragraph(
        "Dataset: Synthetic learning and testing data",
        normal_style
    ))

    story.append(PageBreak())

    # PAGE 2: CONSOLIDATED SUMMARY

    story.append(Paragraph(
        "CONSOLIDATED BILLING SUMMARY",
        title_style
    ))

    summary_data = [
        ["Description", "Value"],
        ["Parent Account", PARENT_ID],
        ["Billing Period", BILLING_PERIOD],
        ["Child Accounts", str(
            parent_summary["number_of_child_accounts"]
        )],
        ["Total Consumption",
         f'{parent_summary["total_units"]:,} kWh'],
        ["Consolidated Amount",
         f'Rs. {parent_summary["consolidated_amount"]:,.2f}']
    ]

    story.append(create_table(
        summary_data, [75 * mm, 90 * mm]
    ))

    story.append(Spacer(1, 15 * mm))

    story.append(Paragraph(
        "Child Account Overview",
        heading_style
    ))

    overview_data = [
        ["Account ID", "Location", "Units", "Amount"]
    ]

    for account in accounts:
        overview_data.append([
            account["child_account_id"],
            account["location"],
            f'{account["total_units"]:,}',
            f'{account["total_amount"]:,.2f}'
        ])

    story.append(create_table(
        overview_data,
        [35 * mm, 50 * mm, 30 * mm, 50 * mm]
    ))

    story.append(PageBreak())

    # PAGES 3-27: FOUR CHILD ACCOUNTS PER PAGE

    for page_index in range(0, len(accounts), 4):

        account_group = accounts[page_index:page_index + 4]

        story.append(Paragraph(
            f"CHILD ACCOUNT DETAILS - PAGE "
            f"{(page_index // 4) + 1}",
            title_style
        ))

        for account in account_group:

            story.append(Paragraph(
                f'Account: {account["child_account_id"]} '
                f'- {account["location"]}',
                heading_style
            ))

            detail_data = [
                ["Field", "Value"],
                ["Previous Reading",
                 f'{account["previous_reading"]} kWh'],
                ["Current Reading",
                 f'{account["current_reading"]} kWh'],
                ["Total Units",
                 f'{account["total_units"]} kWh'],
                ["Peak Units",
                 f'{account["peak_units"]} kWh'],
                ["Off-Peak Units",
                 f'{account["off_peak_units"]} kWh'],
                ["Peak Charges",
                 f'Rs. {account["peak_charges"]:,.2f}'],
                ["Off-Peak Charges",
                 f'Rs. {account["off_peak_charges"]:,.2f}'],
                ["Fuel Charges",
                 f'Rs. {account["fuel_charges"]:,.2f}'],
                ["Fixed Charges",
                 f'Rs. {account["fixed_charges"]:,.2f}'],
                ["Regulatory Fees",
                 f'Rs. {account["regulatory_fees"]:,.2f}'],
                ["Tax",
                 f'Rs. {account["tax"]:,.2f}'],
                ["Total Amount",
                 f'Rs. {account["total_amount"]:,.2f}']
            ]

            story.append(create_table(
                detail_data,
                [75 * mm, 90 * mm]
            ))

            story.append(Spacer(1, 5 * mm))

        if page_index + 4 < len(accounts):
            story.append(PageBreak())

    # PAGE 28: TARIFF RULES

    story.append(PageBreak())

    story.append(Paragraph(
        "TARIFF AND BILLING RULES",
        title_style
    ))

    tariff_data = [
        ["Charge", "Rate", "Description"],
        ["Peak Energy", "Rs. 10/kWh", "Peak consumption"],
        ["Off-Peak Energy", "Rs. 6/kWh", "Off-peak consumption"],
        ["Fuel Charge", "Rs. 1.20/kWh", "Fuel adjustment"],
        ["Fixed Charge", "Rs. 250", "Per child account"],
        ["Regulatory Fee", "Rs. 100", "Per child account"],
        ["Tax", "5%", "Applied to subtotal"]
    ]

    story.append(create_table(
        tariff_data,
        [40 * mm, 40 * mm, 85 * mm]
    ))

    # PAGE 29: CHARGE DEFINITIONS

    story.append(PageBreak())

    story.append(Paragraph(
        "CHARGE DEFINITIONS",
        title_style
    ))

    definitions = [
        ("Peak Charges",
         "Peak units multiplied by peak tariff rate."),
        ("Off-Peak Charges",
         "Off-peak units multiplied by off-peak tariff rate."),
        ("Energy Charges",
         "Sum of peak and off-peak charges."),
        ("Fuel Charges",
         "Total consumption multiplied by fuel rate."),
        ("Tax",
         "Five percent of the subtotal."),
        ("Total Amount",
         "Energy + fuel + fixed + regulatory + tax.")
    ]

    for heading, description in definitions:
        story.append(Paragraph(heading, heading_style))
        story.append(Paragraph(description, normal_style))
        story.append(Spacer(1, 8 * mm))

    # PAGE 30: RECONCILIATION NOTES

    story.append(PageBreak())

    story.append(Paragraph(
        "RECONCILIATION AND VALIDATION NOTES",
        title_style
    ))

    notes = [
        "All account records are synthetic.",
        "Each child account belongs to one parent account.",
        "Total units equal peak units plus off-peak units.",
        "Current meter reading equals previous reading plus total units.",
        "Energy charges equal peak charges plus off-peak charges.",
        "Account totals include energy, fuel, fixed and regulatory charges and tax.",
        "Parent consolidated amount equals the sum of all child account amounts.",
        "The tariff values are illustrative and are not official electricity tariffs."
    ]

    for note in notes:
        story.append(Paragraph(
            f"- {note}", normal_style
        ))
        story.append(Spacer(1, 6 * mm))

    document.build(story)


# --------------------------------------------------
# 7. SAVE JSON AND CSV
# --------------------------------------------------

def save_structured_data(accounts, parent_summary):

    output = {
        "parent_summary": parent_summary,
        "child_accounts": accounts
    }

    with open(JSON_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    dataframe = pd.DataFrame(accounts)
    dataframe.to_csv(CSV_PATH, index=False)


# --------------------------------------------------
# 8. MAIN EXECUTION
# --------------------------------------------------

def main():

    print("Generating 100 synthetic child accounts...")

    accounts = generate_child_accounts(100)

    parent_summary = generate_parent_summary(accounts)

    print("Generating enterprise utility PDF...")

    generate_pdf(accounts, parent_summary)

    print("Saving JSON and CSV data...")

    save_structured_data(accounts, parent_summary)

    print("\nPROJECT GENERATION COMPLETED")

    print(f"Child Accounts: {len(accounts)}")

    print(
        "Consolidated Amount: Rs. "
        f'{parent_summary["consolidated_amount"]:,.2f}'
    )

    print(f"PDF: {PDF_PATH}")
    print(f"JSON: {JSON_PATH}")
    print(f"CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()
