"""Generate a 12-page scanned-style image-only PDF for the Image-to-Text RAG pipeline.

Each page is rendered onto a high-DPI raster image using Pillow (with headers,
footers, page numbers, intentional whitespace, occasional duplicate boilerplate,
smart quotes, and subtle scan noise) and embedded into a PDF with no selectable
text layer so OCR is genuinely required.
"""

from __future__ import annotations

import io
import os
import random
import textwrap
from pathlib import Path
from typing import List, Tuple

import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont


HEADER_TEXT = "AetherGrid Cloud Operations Handbook  |  CONFIDENTIAL"
FOOTER_TEXT = "AetherGrid Infrastructure Engineering — Internal Policy v3.4"


PAGES: List[Tuple[str, List[str]]] = [
    (
        "Section 1: Platform Overview & Environment Tiers",
        [
            "AetherGrid operates a multi-region cloud orchestration platform designed for "
            "low-latency financial and telemetry workloads. All production services must run "
            "across at least three availability zones with automated health checks every 5 seconds.",
            "Environments are strictly segmented into three tiers: Production (prod-global), "
            "Staging (stg-mirror), and Sandbox (sbx-dev). Cross-environment network traffic "
            "between Sandbox and Production is blocked at the VPC transit gateway.",
            "Services are further classified by criticality. Tier-0 services include Identity "
            "Broker, Edge Gateway, and Ledger Core; these require dual-region active-active "
            "deployment. Tier-1 services cover Telemetry Ingest and Billing Metering, while Tier-2 "
            "covers internal dashboards and batch reporting jobs.",
            "Notice:   Production   deployments   require   two   approving   maintainers   in   CI/CD.",
            "Notice:   Production   deployments   require   two   approving   maintainers   in   CI/CD.",
        ],
    ),
    (
        "Section 2: Service Level Agreements (SLAs) & Latency Targets",
        [
            "AetherGrid guarantees 99.99% monthly uptime for Tier-0 Core Gateway endpoints "
            "and 99.95% monthly uptime for Tier-1 Telemetry Ingest APIs. Scheduled maintenance "
            "windows occur on Sundays between 02:00 UTC and 04:00 UTC with 72 hours prior notice.",
            "Latency targets are measured at the regional ingress load balancer. For Core Gateway "
            "requests, p50 latency must remain under 12 ms and p99 latency must stay below 45 ms. "
            "Requests exceeding 2,000 ms trigger automatic upstream circuit breaking.",
            "If monthly availability falls between 99.90% and 99.99% for Tier-0 services, "
            "affected enterprise customers receive a 10% service credit. Availability between "
            "99.00% and 99.90% yields a 25% credit, and anything below 99.00% triggers a 50% credit.",
            "Note:   SLA   credit   claims   must   be   filed   within   15   business   days.",
        ],
    ),
    (
        "Section 3: Authentication, mTLS & API Key Rotation",
        [
            "All service-to-service communication inside the AetherGrid mesh requires mutual TLS "
            "(mTLS 1.3) using short-lived X.509 certificates issued by the internal Vault PKI. "
            "Workload certificates expire every 24 hours and are automatically renewed at 16 hours.",
            "External REST clients must authenticate using HMAC-SHA256 signed bearer tokens "
            "combined with the X-Aether-Signature request header. Static API keys must be rotated "
            "every 90 days; keys older than 90 days enter a 7-day warning state before hard revocation.",
            "When a client presents an expired or revoked mTLS certificate, the Edge Gateway "
            "rejects the handshake with error code ERR-4018 and logs the fingerprint to the "
            "security audit stream. Emergency key revocation propagates globally within 10 seconds.",
            "Security reminder:  Never  commit  signing  secrets  to  source  repositories.",
            "Security reminder:  Never  commit  signing  secrets  to  source  repositories.",
        ],
    ),
    (
        "Section 4: API Rate Limiting & Quota Enforcement",
        [
            "Public API gateways enforce a distributed token-bucket rate limiter backed by "
            "regional Redis clusters. Standard tenant accounts receive a sustained quota of "
            "1,200 requests per minute with a maximum burst allowance of 200 requests per second.",
            "Enterprise tenants on dedicated shards receive 12,000 requests per minute and a "
            "burst allowance of 1,500 requests per second. Write endpoints (POST, PUT, DELETE) "
            "consume 3 tokens per request, whereas read endpoints (GET, HEAD) consume 1 token.",
            "Exceeding the burst or sustained threshold returns HTTP 429 with internal error "
            "code ERR-4291 and a Retry-After response header specifying exact cooldown seconds. "
            "Clients that ignore Retry-After for more than 60 consecutive seconds face temporary "
            "IP-level throttling for 15 minutes.",
            "Rate   limit   headers   include   X-RateLimit-Remaining   and   X-RateLimit-Reset.",
        ],
    ),
    (
        "Section 5: Incident Severity Classification (SEV-0 to SEV-3)",
        [
            "Incidents are categorized into four severity levels based on customer impact and "
            "data integrity risk. SEV-0 denotes a total platform outage, active security breach, "
            "or confirmed data corruption affecting multiple tenants; PagerDuty response SLA is 5 minutes.",
            "SEV-1 indicates severe degradation of a Tier-0 service or partial regional outage "
            "impacting more than 10% of production traffic; initial responder acknowledgment is "
            "required within 15 minutes. SEV-2 covers single-tenant issues or non-critical feature "
            "failures with a 1-hour response SLA.",
            "SEV-3 represents minor cosmetic defects, documentation mismatches, or low-priority "
            "staging alerts handled during standard business hours within 1 business day.",
            "Escalation rule:   Unacknowledged   SEV-0   pages   escalate   after   5   minutes.",
        ],
    ),
    (
        "Section 6: Incident Escalation & War Room Protocol",
        [
            "Upon declaring a SEV-0 or SEV-1 incident, the on-call engineer becomes the initial "
            "Incident Commander (IC) and opens the dedicated Slack channel #inc-warroom along with "
            "the live video bridge. The IC assigns a Scribe to record timeline events in UTC.",
            "External customer status page updates must be published within 20 minutes of incident "
            "declaration and refreshed every 30 minutes until resolution. Only the Communications "
            "Lead may post public updates to status.aethergrid.io.",
            "A blameless postmortem document is mandatory for all SEV-0, SEV-1, and repeat SEV-2 "
            "incidents. The draft postmortem must be completed within 48 hours of mitigation, "
            "reviewed in the Friday Reliability Forum, and tracked with Jira action items.",
            "War room rule:  Maintain  single-threaded  voice  communication  during  mitigation.",
            "War room rule:  Maintain  single-threaded  voice  communication  during  mitigation.",
        ],
    ),
    (
        "Section 7: Database Failover & Backup Retention",
        [
            "AetherGrid runs PostgreSQL 16 clusters in a synchronous primary-standby topology "
            "with Patroni managing consensus via etcd. Automated failover is triggered if the "
            "primary node misses three consecutive 2-second heartbeat checks.",
            "The Recovery Point Objective (RPO) for Ledger Core databases is at most 15 seconds, "
            "and the Recovery Time Objective (RTO) is at most 4 minutes. Continuous Write-Ahead "
            "Log (WAL) archiving streams every 10 seconds to encrypted object storage.",
            "Full base backups execute daily at 01:00 UTC and are retained for 35 days alongside "
            "point-in-time WAL segments. Every Sunday at 05:00 UTC, an automated restore drill "
            "hydrates a snapshot into an isolated verification cluster and runs checksum queries.",
            "Database   administrators   must   never   disable   synchronous_commit   in   prod.",
        ],
    ),
    (
        "Section 8: Kubernetes Autoscaling & Resource Quotas",
        [
            "Stateless microservices run on managed Kubernetes clusters with Horizontal Pod "
            "Autoscalers (HPA) configured to scale out when average CPU utilization exceeds 70% "
            "or memory utilization exceeds 80% over a 2-minute stabilization window.",
            "All Tier-0 and Tier-1 deployments must specify a PodDisruptionBudget (PDB) with "
            "minAvailable set to at least 2 replicas so node drains never take down a service. "
            "Every container must define explicit CPU/memory requests and hard memory limits.",
            "If a pod exceeds its cgroup memory limit, the kubelet terminates it with OOMKilled "
            "and raises alert code ERR-5034 in Prometheus. Scale-down cooldown is set to 5 minutes "
            "to prevent flapping during bursty traffic waves.",
            "Cluster rule:   HostPath   volumes   are   prohibited   for   application   workloads.",
        ],
    ),
    (
        "Section 9: Billing, Usage Metering & Overage Policies",
        [
            "Usage metering aggregates compute vCPU-seconds, storage GB-hours, and outbound "
            "network egress every 60 seconds. Standard plans include 5 TB of monthly outbound "
            "egress free of charge; traffic beyond 5 TB is billed at $0.085 per GB.",
            "Billing alerts notify organization admins via email and webhook when monthly usage "
            "reaches 80% and 100% of their configured spend threshold. AetherGrid does not "
            "immediately hard-stop production workloads when soft budget caps are crossed.",
            "Overdue invoices trigger an automated reminder on day 3, an account warning banner "
            "on day 7, and a 14-day grace period before non-critical Sandbox and Staging resources "
            "are throttled. Production workloads are never suspended without VP Finance sign-off.",
            "Billing   disputes   must   reference   the   monthly   invoice   UUID.",
            "Billing   disputes   must   reference   the   monthly   invoice   UUID.",
        ],
    ),
    (
        "Section 10: Compliance, Audit Logging & Data Residency",
        [
            "AetherGrid maintains annual SOC 2 Type II and ISO 27001 certifications. Every "
            "control-plane mutation, IAM policy edit, and secret access event emits an immutable "
            "structured JSON audit record signed with a SHA-256 hash chain.",
            "Audit logs are replicated to Write-Once-Read-Many (WORM) S3 buckets with Object Lock "
            "enabled in Compliance Mode and retained for exactly 7 years. No engineer, including "
            "root administrators, can delete or alter locked audit objects prior to expiration.",
            "Tenants subject to GDPR data residency requirements must pin their primary storage "
            "and failover replicas to the eu-west-1 (Frankfurt) or eu-central-1 regions. Cross-border "
            "telemetry export strips all personally identifiable fields before aggregation.",
            "Compliance note:   Access   reviews   occur   on   a   quarterly   cadence.",
        ],
    ),
    (
        "Section 11: Disaster Recovery & Chaos Engineering Drills",
        [
            "To validate multi-region resilience, the Reliability Engineering team executes a "
            "scheduled Disaster Recovery (DR) regional evacuation drill on the first Wednesday "
            "of every calendar quarter at 14:00 UTC.",
            "During GameDay chaos experiments, automated fault injection tools may introduce "
            "packet loss, DNS blackholing, or pod termination, but the maximum allowed blast "
            "radius is strictly capped at 5% of regional production traffic.",
            "Every chaos experiment requires a pre-approved rollback trigger and a live kill-switch "
            "monitored by two engineers. If p99 latency exceeds 90 ms or error rates cross 0.5% "
            "for 60 seconds, the experiment aborts automatically within 3 seconds.",
            "Chaos   drills   are   frozen   during   major   holiday   shopping   weeks.",
        ],
    ),
    (
        "Section 12: Service Decommissioning & Onboarding Checklist",
        [
            "Retiring a deprecated microservice requires a 30-day advance deprecation notice sent "
            "to all downstream consumers and registered in the Service Catalog. Seven days prior "
            "to shutdown, DNS record TTL values must be lowered to 60 seconds.",
            "Once traffic drops to zero for 72 consecutive hours, operators execute a cryptographic "
            "data wipe using the CLI command aetherctl purge --verify, which shreds encryption "
            "keys and writes a signed deletion certificate to the compliance ledger.",
            "New engineering hires must complete the 5-step onboarding checklist in week one: "
            "(1) enable hardware MFA on SSO, (2) install aetherctl CLI, (3) pass the mTLS "
            "security quiz, (4) shadow a SEV-2 on-call rotation, and (5) deploy a canary service "
            "to stg-mirror.",
            "End   of   Handbook   —   Contact   sre-leads@aethergrid.io   for   amendments.",
        ],
    ),
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _render_page_image(
    page_num: int,
    total_pages: int,
    title: str,
    paragraphs: List[str],
    rng: random.Random,
) -> Image.Image:
    width, height = 1654, 2339  # ~200 DPI A4
    bg_tone = rng.randint(248, 253)
    img = Image.new("RGB", (width, height), (bg_tone, bg_tone, bg_tone - 2))
    draw = ImageDraw.Draw(img)

    font_header = _load_font(24, bold=False)
    font_title = _load_font(42, bold=True)
    font_body = _load_font(30, bold=False)
    font_footer = _load_font(24, bold=False)

    margin_x = 130
    y = 95

    # Header + horizontal divider
    draw.text((margin_x, y), HEADER_TEXT, fill=(70, 70, 75), font=font_header)
    draw.text((width - margin_x - 190, y), f"Page {page_num} of {total_pages}", fill=(70, 70, 75), font=font_header)
    y += 45
    draw.line([(margin_x, y), (width - margin_x, y)], fill=(150, 150, 160), width=2)
    y += 75

    # Section title
    for line in textwrap.wrap(title, width=48):
        draw.text((margin_x, y), line, fill=(18, 24, 38), font=font_title)
        y += 58
    y += 35

    # Body paragraphs (intentionally include hyphenated wrap & typographic dashes/quotes on some lines)
    for idx, para in enumerate(paragraphs):
        wrapped = textwrap.wrap(para, width=68)
        for line in wrapped:
            draw.text((margin_x, y), line, fill=(24, 24, 28), font=font_body)
            y += 46
        y += 34 if idx < len(paragraphs) - 1 else 20

    # Footer + divider
    footer_y = height - 135
    draw.line([(margin_x, footer_y), (width - margin_x, footer_y)], fill=(150, 150, 160), width=2)
    draw.text((margin_x, footer_y + 22), FOOTER_TEXT, fill=(80, 80, 85), font=font_footer)
    draw.text((width - margin_x - 130, footer_y + 22), f"- {page_num} -", fill=(80, 80, 85), font=font_footer)

    # Subtle scan-like imperfection (tiny rotation + very slight blur) while staying crisp for Tesseract
    angle = rng.uniform(-0.25, 0.25)
    img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=(bg_tone, bg_tone, bg_tone - 2))
    img = img.filter(ImageFilter.GaussianBlur(radius=0.2))
    return img


def generate_pdf(output_pdf: Path, save_page_images_dir: Path | None = None) -> Path:
    """Create the 12-page image-only scanned PDF at `output_pdf`."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    if save_page_images_dir is not None:
        save_page_images_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    doc = pymupdf.open()
    total_pages = len(PAGES)

    for idx, (title, paragraphs) in enumerate(PAGES, start=1):
        img = _render_page_image(idx, total_pages, title, paragraphs, rng)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        if save_page_images_dir is not None:
            (save_page_images_dir / f"page_{idx:02d}.png").write_bytes(png_bytes)

        # Standard A4 size in PDF points (595 x 842)
        pdf_page = doc.new_page(width=595, height=842)
        pdf_page.insert_image(pdf_page.rect, stream=png_bytes)

    doc.save(str(output_pdf), deflate=True, garbage=4)
    doc.close()
    return output_pdf


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    out = project_root / "data" / "handbook_scanned.pdf"
    pages_dir = project_root / "data" / "page_images"
    generate_pdf(out, save_page_images_dir=pages_dir)
    print(f"Generated {len(PAGES)}-page scanned PDF at {out} and PNGs in {pages_dir}")
