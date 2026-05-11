from pathlib import Path
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path(__file__).parent.parent / "data"

_POLICY_TEXTS = {
    "ShieldGuard Home Insurance (HO-3)": """
ShieldGuard Home Insurance Policy – Standard HO-3 Coverage

COVERED PERILS
Fire and smoke damage; Windstorm and hail; Theft and vandalism;
Water damage from plumbing failures; Falling objects; Electrical surges.

COVERAGE COMPONENTS
1. Dwelling Coverage – Protects the physical structure of your home.
2. Personal Property – Covers belongings up to 50 % of dwelling coverage.
3. Liability Protection – Up to $300,000 for bodily injury or property damage claims filed against you.
4. Additional Living Expenses (ALE) – Up to 20 % of dwelling value if the home becomes uninhabitable.
5. Other Structures – Detached garages, fences, sheds covered at 10 % of dwelling.

EXCLUSIONS
Flood damage (requires separate NFIP policy); Earthquake (separate rider needed);
Normal wear and tear; Pest/mold damage; Intentional acts.

DEDUCTIBLES  $500 – $5,000 (customer choice). Higher deductible = lower premium.

PREMIUM FACTORS  Home value, location, age of roof, claims history, credit score.

CLAIMS PROCESS  Report within 48 hours: call 1-800-SHIELD-1 or use the mobile app.
A claims adjuster will schedule an inspection within 3 business days.
Approved payments are issued within 10 business days.
""",
    "ShieldGuard Auto Insurance": """
ShieldGuard Auto Insurance – Full Coverage Plan

COVERAGE OPTIONS

1. Liability (Mandatory in most states)
   Bodily injury: $25,000 per person / $50,000 per accident minimum.
   Property damage: $15,000 minimum.

2. Collision Coverage
   Pays for vehicle repairs after an at-fault or no-fault collision.
   Deductible: $250 – $2,000.

3. Comprehensive Coverage
   Theft, vandalism, natural disasters, animal collisions.
   Deductible: $100 – $1,500.

4. Uninsured / Underinsured Motorist (UM/UIM)
   Protects you when the other driver has no or insufficient insurance.

5. Medical Payments (MedPay)
   Covers medical expenses for you and passengers regardless of fault: $1,000 – $10,000.

6. Roadside Assistance & Rental Reimbursement  Available as add-ons.

DISCOUNTS AVAILABLE
Safe driver (3+ yr clean record): 15 %; Multi-policy: 10 %;
Good student: 8 %; Anti-theft device: 5 %; Defensive driving course: 5 %.

CLAIMS PROCESS
Report the accident within 24 hours. Document damage with photos.
File a police report for accidents above $500 in damage.
Use ShieldGuard-approved repair shops for faster, guaranteed repairs.
""",
    "ShieldGuard Life Insurance": """
ShieldGuard Life Insurance – Term and Whole Life Options

TERM LIFE INSURANCE
Coverage periods: 10, 20, or 30 years.
Coverage amounts: $100,000 – $5,000,000.
Level premiums locked in for the selected term.
Convertible to whole life within the first 10 years without a medical exam.
No cash value accumulation; purely a death benefit.

WHOLE LIFE INSURANCE
Lifetime coverage (to age 121).
Fixed premiums that never increase.
Guaranteed cash value growth at 4 % per year.
Policy loans available up to 90 % of accumulated cash value.
Annual dividend participation (non-guaranteed).

ELIGIBILITY
Age 18–75 for term life; age 18–65 for whole life.
Medical exam required for coverage over $500,000.
Simplified no-exam options available up to $250,000.

BENEFICIARY RULES
Name primary and contingent beneficiaries; update anytime.
Death benefit paid income-tax-free to individual beneficiaries.
Creditors generally cannot claim the death benefit if a named person is the beneficiary.

AVAILABLE RIDERS
Waiver of Premium on total disability;
Accidental Death Benefit (2× the face amount);
Child Term Rider (covers all children under one flat rate);
Critical Illness Rider (lump-sum payout on diagnosis).
""",
    "ShieldGuard Health Insurance": """
ShieldGuard Health Insurance – Comprehensive Health Plan

PLAN METAL TIERS
Bronze: 60/40 cost-sharing after deductible.
Silver: 70/30 cost-sharing after deductible.
Gold:   80/20 cost-sharing after deductible.
Platinum: 90/10 cost-sharing after deductible.

COVERED SERVICES
Preventive care (100 % covered, no deductible required);
Emergency room visits; Hospitalization and surgery;
Mental health and substance use treatment;
Prescription drugs (4-tier formulary);
Maternity and newborn care; Rehabilitation services;
Lab work and diagnostic imaging.

ANNUAL COST LIMITS
Out-of-pocket maximum: $7,550 individual / $15,100 family.
No lifetime or annual benefit limits allowed under federal law.

NETWORK OPTIONS
PPO: See any provider, in- or out-of-network. No referral needed.
HMO: In-network only; requires PCP referral for specialists.
EPO: In-network only; no referral needed.

PRESCRIPTION DRUG COPAYS
Tier 1 Generic: $10; Tier 2 Preferred Brand: $35;
Tier 3 Non-Preferred Brand: $60; Tier 4 Specialty: 20 % coinsurance.

PRE-EXISTING CONDITIONS
Under current law, pre-existing conditions cannot be used to deny coverage
or charge higher premiums for ACA-compliant individual and group plans.

APPEALS
You have the right to appeal any coverage denial within 180 days of receiving it.
""",
    "ShieldGuard Insurance FAQ": """
ShieldGuard Insurance – Frequently Asked Questions

Q: How do I file a claim?
A: File 24/7 via the mobile app, web portal, or by calling 1-800-SHIELD-1.
Have your policy number, date of incident, and incident description ready.

Q: How long does a claim take?
A: Simple claims resolve in 5–7 business days. Complex claims may take 30–45 days.
You receive SMS/email status updates throughout.

Q: Will filing a claim raise my premium?
A: Possibly. A first at-fault auto or home claim typically raises rates 20–40 %.
Comprehensive claims (weather, theft) have a smaller impact.
After 3 consecutive claims-free years, a discount is applied automatically.

Q: What is a deductible?
A: The amount you pay out-of-pocket before your insurance covers the rest.
A $1,000 deductible means you pay the first $1,000 of a covered loss.

Q: What is actual cash value vs. replacement cost value?
A: Actual Cash Value (ACV) pays the depreciated value of the lost/damaged item.
Replacement Cost Value (RCV) pays what it costs to replace it new today.
RCV policies cost more but provide significantly better protection.

Q: Can I bundle multiple policies?
A: Yes. Home + Auto bundles save up to 25 %. Life + Health bundles save up to 15 %.
Ask your agent for a multi-policy quote.

Q: How is my premium calculated?
A: Premiums are based on coverage amount, deductible, your claims history,
credit score, location, and policy-specific risk factors (e.g., driving record for auto).

Q: What happens if I miss a premium payment?
A: A 30-day grace period applies. After that, the policy may lapse.
Reinstatement is available within 6 months upon payment of overdue premiums.

Q: How do I update my policy?
A: Call your agent, log into the online portal, or visit any ShieldGuard branch.
Most changes take effect immediately or at the start of the next billing cycle.

Q: Does insurance cover pre-existing medical conditions?
A: ACA-compliant health plans must cover pre-existing conditions without
charging higher premiums. For life insurance, pre-existing conditions
may affect premiums based on individual medical underwriting.

Q: How do I cancel my policy?
A: Submit a written cancellation request to your agent or through the portal.
Unearned premium is refunded on a pro-rated basis.
""",
}

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=80,
    separators=["\n\n", "\n", ". ", " "],
)


def _clean(text: str) -> str:
    return " ".join(str(text).split())


def load_qa_documents(max_docs: int = 500) -> list[Document]:
    path = DATA_DIR / "insurance_Q&A" / "question_answer.csv"
    df = pd.read_csv(path).head(max_docs)
    docs = []
    for _, row in df.iterrows():
        question = _clean(row["question"])
        answer = _clean(row["answer"])
        docs.append(
            Document(
                page_content=f"Question: {question}\nAnswer: {answer}",
                metadata={"source": "insurance_qa", "type": "Q&A", "doc_id": str(row["id"])},
            )
        )
    return docs


def load_claims_documents(max_docs: int = 80) -> list[Document]:
    path = DATA_DIR / "claims&policy" / "insurance_dataset.csv"
    df = pd.read_csv(path).dropna().head(max_docs)
    docs = []
    for _, row in df.iterrows():
        content = (
            f"Insurance Claim Record: A {int(row['Age'])}-year-old {row['Gender']} "
            f"with a {row['Education']} degree, working as a {row['Occupation']}. "
            f"Annual income: ${int(row['Income']):,}. "
            f"Marital status: {row['Marital_Status']}. "
            f"Submitted a claim for ${float(row['Claim_Amount']):,.2f}."
        )
        docs.append(
            Document(
                page_content=content,
                metadata={"source": "claims_data", "type": "claim_record"},
            )
        )
    return docs


def load_synthetic_policy_documents(max_docs: int = 80) -> list[Document]:
    path = DATA_DIR / "claims&policy" / "data_synthetic.csv"
    df = pd.read_csv(path).dropna(subset=["Customer ID", "Policy Type", "Coverage Amount"]).head(max_docs)
    risk_map = {0: "Low", 1: "Medium", 2: "High", 3: "Very High"}
    docs = []
    for _, row in df.iterrows():
        risk = risk_map.get(int(row.get("Risk Profile", 0)), "Unknown")
        content = (
            f"Customer Policy Summary: Age {row['Age']}, {row['Gender']}, {row['Marital Status']}. "
            f"Occupation: {row['Occupation']}, Annual Income: ${int(row['Income Level']):,}. "
            f"Insurance product owned: {row.get('Insurance Products Owned', 'N/A')}. "
            f"Policy Type: {row['Policy Type']}. "
            f"Coverage Amount: ${int(row['Coverage Amount']):,}. "
            f"Annual Premium: ${int(row['Premium Amount']):,}. "
            f"Deductible: ${int(row['Deductible']):,}. "
            f"Risk Profile: {risk}. "
            f"Credit Score: {row.get('Credit Score', 'N/A')}. "
            f"Driving Record: {row.get('Driving Record', 'N/A')}. "
            f"Previous Claims: {row.get('Previous Claims History', 'N/A')}."
        )
        docs.append(
            Document(
                page_content=content,
                metadata={
                    "source": "synthetic_data",
                    "type": "customer_policy",
                    "customer_id": str(int(row["Customer ID"])),
                },
            )
        )
    return docs


def load_policy_documents() -> list[Document]:
    docs = []
    for title, text in _POLICY_TEXTS.items():
        chunks = _splitter.create_documents(
            [text.strip()],
            metadatas=[{"source": "policy_document", "type": "policy", "title": title}],
        )
        docs.extend(chunks)
    return docs


def load_all_documents() -> list[Document]:
    all_docs: list[Document] = []
    all_docs.extend(load_qa_documents(max_docs=500))
    all_docs.extend(load_claims_documents(max_docs=80))
    all_docs.extend(load_synthetic_policy_documents(max_docs=80))
    all_docs.extend(load_policy_documents())
    return all_docs
