"""Ask in plain words, in English or Arabic. The answer is calculated, never written by a model."""

import uuid
from typing import Literal

from fastapi import APIRouter
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.claude import Claude
from app.content.channels import BY_KEY, PAID, channel_name
from app.core import metrics
from app.core.errors import AppError
from app.core.schemas import ERROR_RESPONSES, ApiModel
from app.deps import ServicesDep
from app.modules.analytics import reports
from app.modules.analytics.schemas import KpiKey, PerformanceRow, PeriodOut
from app.modules.analytics.service import check_model, period_of
from app.modules.ask.plan import AskPlan, Intent, Metric, make_plan
from app.modules.auth.deps import AuthUser, LimiterDep
from app.modules.budget.service import load_judge, load_planner
from app.modules.budget.service import make_plan as plan_budget
from app.modules.workspaces.access import require_workspace
from app.modules.workspaces.models import Workspace
from app.pipeline.classify import clean

router = APIRouter(tags=["ask"], responses=ERROR_RESPONSES)
Locale = Literal["en", "ar"]
Unit = Literal["money", "ratio", "count", "percent"]
Page = Literal["overview", "attribution", "campaigns", "budget", "health"]


class AskIn(ApiModel):
    question: str = Field(min_length=2, max_length=500)
    locale: Locale = "en"
    model: str | None = None


class Fact(ApiModel):
    label: str
    value: float | None
    previous: float | None = None
    unit: Unit


class AskOut(ApiModel):
    question: str
    answer: str
    facts: list[Fact]
    intent: Intent
    metric: Metric
    channels: list[str]
    period: PeriodOut
    model: str
    source: Literal["ai", "rules"] = Field(description="Who understood the question")
    page: Page | None


class _Words:
    """Sentences in the language of the reader."""

    def __init__(self, ws: Workspace, locale: Locale) -> None:
        self.ws, self.locale = ws, locale

    def say(self, en: str, ar: str) -> str:
        return ar if self.locale == "ar" else en

    def money(self, value: float | None) -> str:
        return "–" if value is None else f"{self.ws.currency} {value:,.0f}"

    def ratio(self, value: float | None) -> str:
        return "–" if value is None else f"{value:.2f}"

    def days(self, n: int) -> str:
        if n == 1:
            return self.say("yesterday", "أمس")
        # Arabic has a dual, and counts 3 to 10 in the plural but 11 and more in the singular.
        arabic = "يومين" if n == 2 else f"{n} أيام" if n <= 10 else f"{n} يومًا"
        return self.say(f"in the last {n} days", f"في آخر {arabic}")

    def name(self, channel: str) -> str:
        return channel_name(channel, self.locale)

    def metric(self, metric: Metric) -> str:
        return self.say(*METRICS[metric])

    def show(self, metric: Metric, value: float | None) -> str:
        if metric == "roas":
            return self.ratio(value)
        if metric == "orders":
            return "–" if value is None else f"{value:,.0f}"
        return self.money(value)


METRICS: dict[Metric, tuple[str, str]] = {
    "roas": ("ROAS", "العائد على الإنفاق"),
    "revenue": ("revenue", "الإيرادات"),
    "spend": ("spend", "الإنفاق"),
    "orders": ("orders", "الطلبات"),
    "cost_per_order": ("cost per order", "تكلفة الطلب"),
}
UNIT: dict[Metric, Unit] = {
    "roas": "ratio",
    "revenue": "money",
    "spend": "money",
    "orders": "count",
    "cost_per_order": "money",
}


TOTALS: tuple[tuple[KpiKey, str, str, Unit], ...] = (
    ("revenue", "Revenue", "الإيرادات", "money"),
    ("orders", "Orders", "الطلبات", "count"),
    ("spend", "Spend", "الإنفاق", "money"),
    ("roas", "ROAS", "العائد", "ratio"),
)


def _fact(words: _Words, row: PerformanceRow, metric: Metric) -> Fact:
    return Fact(
        label=words.name(row.channel),
        value=getattr(row, metric),
        previous=getattr(row.previous, metric),
        unit=UNIT[metric],
    )


@router.post("/workspaces/{workspace_id}/ask", response_model=AskOut)
async def ask(
    workspace_id: uuid.UUID,
    data: AskIn,
    user: AuthUser,
    services: ServicesDep,
    limiter: LimiterDep,
) -> AskOut:
    limiter.hit(f"ask:{user.id}", capacity=20, per_seconds=60)
    question = " ".join(clean(data.question.replace("\n", " ")).split())
    if not question:
        raise AppError("EMPTY_QUESTION", "Write a question", 422)
    async with services.db.session() as session:
        ws, _ = await require_workspace(session, workspace_id, user.id)
        model = check_model(data.model, ws)
    claude: Claude = services.claude
    plan, source = await make_plan(claude, question)  # no database connection is held meanwhile
    if source == "rules":
        metrics.AI_CALLS.labels("ask", "rules").inc()
    async with services.db.session() as session:
        return await _answer(session, ws, plan, source, question, model, _Words(ws, data.locale))


async def _answer(
    session: AsyncSession,
    ws: Workspace,
    plan: AskPlan,
    source: Literal["ai", "rules"],
    question: str,
    model: str,
    w: _Words,
) -> AskOut:
    period = period_of(ws, None, None, plan.days)

    def out(
        answer: str,
        facts: list[Fact],
        page: Page | None,
    ) -> AskOut:
        return AskOut(
            question=question,
            answer=answer,
            facts=facts,
            intent=plan.intent,
            metric=plan.metric,
            channels=plan.channels,
            period=reports.period_out(period),
            model=model,
            source=source,
            page=page,
        )

    days = w.days(plan.days)
    if plan.intent == "unknown":
        return out(
            w.say(
                "I can answer questions about revenue, spend, ROAS, orders, channels, forecasts "
                "and budgets. For example: which channel had the best ROAS last month?",
                "أستطيع الإجابة عن الإيرادات والإنفاق والعائد والطلبات والقنوات والتوقعات "
                "والميزانيات. مثال: ما أفضل قناة من حيث العائد في الشهر الماضي؟",
            ),
            [],
            None,
        )
    if plan.intent in ("summary", "claims", "forecast"):
        o = await reports.overview(session, ws, period, model)
        kpi = o.kpis
        if plan.intent == "claims":
            real = kpi["orders"].value or 0
            over = o.platform_orders / o.credited_orders if o.credited_orders else None
            return out(
                w.say(
                    f"The ad platforms claim {o.platform_orders:,.0f} orders {days}. The shop had "
                    f"{real:,.0f} in total, and {o.credited_orders:,.0f} are credited to ads.",
                    f"تقول المنصات الإعلانية إنها جلبت {o.platform_orders:,.0f} طلبًا {days}. "
                    f"استقبل المتجر {real:,.0f} طلبًا، "
                    f"منها {o.credited_orders:,.0f} بفضل الإعلانات.",
                ),
                [
                    Fact(
                        label=w.say("Claimed by platforms", "حسب المنصات"),
                        value=o.platform_orders,
                        unit="count",
                    ),
                    Fact(label=w.say("All real orders", "كل الطلبات"), value=real, unit="count"),
                    Fact(
                        label=w.say("Credited to ads", "بفضل الإعلانات"),
                        value=o.credited_orders,
                        unit="count",
                    ),
                    Fact(
                        label=w.say("Claimed / credited", "الادعاء ÷ الفعلي"),
                        value=over,
                        unit="ratio",
                    ),
                ],
                "attribution",
            )
        if plan.intent == "forecast" and o.forecast:
            f = o.forecast
            span = (
                w.say(f" ({f.low:.2f} to {f.high:.2f})", f" (من {f.low:.2f} إلى {f.high:.2f})")
                if f.low is not None and f.high is not None
                else ""
            )
            return out(
                w.say(
                    f"ROAS {days} is {w.ratio(f.roas_now)} so far. Once late orders have arrived "
                    f"it should reach {w.ratio(f.roas_mature)}{span}.",
                    f"العائد {days} هو {w.ratio(f.roas_now)} حتى الآن، "
                    f"ومن المتوقع أن يصل إلى "
                    f"{w.ratio(f.roas_mature)}{span} بعد وصول الطلبات المتأخرة.",
                ),
                [
                    Fact(label=w.say("ROAS so far", "العائد الآن"), value=f.roas_now, unit="ratio"),
                    Fact(label=w.say("Expected", "المتوقع"), value=f.roas_mature, unit="ratio"),
                    Fact(
                        label=w.say("Already arrived", "ما وصل منه"),
                        value=f.complete,
                        unit="percent",
                    ),
                ],
                "overview",
            )
        return out(
            w.say(
                f"Revenue {days} was {w.money(kpi['revenue'].value)} from "
                f"{kpi['orders'].value or 0:,.0f} orders. Ads cost {w.money(kpi['spend'].value)}, "
                f"with a ROAS of {w.ratio(kpi['roas'].value)}.",
                f"بلغت الإيرادات {days} {w.money(kpi['revenue'].value)} من "
                f"{kpi['orders'].value or 0:,.0f} طلبًا. كلّفت الإعلانات "
                f"{w.money(kpi['spend'].value)} بعائد {w.ratio(kpi['roas'].value)}.",
            ),
            [
                Fact(label=w.say(en, ar), value=kpi[k].value, previous=kpi[k].previous, unit=unit)
                for k, en, ar, unit in TOTALS
            ],
            "overview",
        )
    if plan.intent == "why_change":
        e = await reports.explain(session, ws, period, model)
        if not e.effects or e.roas_before is None or e.roas_after is None:
            return out(
                w.say("There is nothing to compare yet.", "لا توجد بيانات كافية للمقارنة."),
                [],
                None,
            )
        top = e.effects[0]
        causes = {
            "budget_mix": w.say("its share of the budget", "حصتها من الميزانية"),
            "conversion_rate": w.say("how often its visitors buy", "معدل شراء زوارها"),
            "order_value": w.say("the size of its orders", "قيمة طلباتها"),
            "click_price": w.say("the price of its clicks", "سعر نقراتها"),
        }
        cause = max(causes, key=lambda c: abs(getattr(top, c)))
        return out(
            w.say(
                f"ROAS went from {e.roas_before:.2f} to {e.roas_after:.2f} {days}. "
                f"{w.name(top.channel)} moved it most ({top.total:+.2f}), mainly through "
                f"{causes[cause]}.",
                f"تغيّر العائد من {e.roas_before:.2f} إلى {e.roas_after:.2f} {days}. "
                f"الأثر الأكبر من {w.name(top.channel)} ({top.total:+.2f})، وأهم سبب هو "
                f"{causes[cause]}.",
            ),
            [Fact(label=w.name(x.channel), value=x.total, unit="ratio") for x in e.effects[:6]],
            "campaigns",
        )
    if plan.intent == "budget":
        planner = await load_planner(session, ws, model)
        judge = await load_judge(session, ws, model, planner)
        best = plan_budget(planner, judge, None, {})
        moves = sorted(planner.now, key=lambda c: best.spend[c] - planner.now[c])
        less, more = moves[0], moves[-1]
        return out(
            w.say(
                f"With the same total, spend more on {w.name(more)} "
                f"({w.money(planner.now[more])} to {w.money(best.spend[more])} a day) and less on "
                f"{w.name(less)} ({w.money(planner.now[less])} to {w.money(best.spend[less])}). "
                f"Expected gain: {w.money(best.gain.expected)} of revenue a day.",
                f"بالميزانية نفسها، زد الإنفاق على {w.name(more)} "
                f"(من {w.money(planner.now[more])} إلى {w.money(best.spend[more])} يوميًا) "
                f"وقلّله على {w.name(less)} (من {w.money(planner.now[less])} "
                f"إلى {w.money(best.spend[less])}). "
                f"المكسب المتوقع: {w.money(best.gain.expected)} يوميًا.",
            ),
            [
                Fact(label=w.name(c), value=best.spend[c], previous=planner.now[c], unit="money")
                for c in reversed(moves)
            ],
            "budget",
        )

    table = await reports.performance(session, ws, period, model, "order", by_campaign=False)
    rows = [r for r in table.rows if r.channel in BY_KEY]
    if plan.channels:
        rows = [r for r in rows if r.channel in plan.channels]
    elif plan.metric in ("roas", "spend", "cost_per_order"):
        rows = [r for r in rows if r.channel in PAID]
    rows = [r for r in rows if getattr(r, plan.metric) is not None]
    low_is_good = plan.metric == "cost_per_order"
    rows.sort(key=lambda r: getattr(r, plan.metric), reverse=plan.worst_first == low_is_good)
    if not rows:
        return out(
            w.say(
                f"There are no numbers for this question {days}.",
                f"لا توجد أرقام لهذا السؤال {days}.",
            ),
            [],
            "campaigns",
        )
    first = rows[0]
    value = w.show(plan.metric, getattr(first, plan.metric))
    facts = [_fact(w, r, plan.metric) for r in rows[:8]]
    if plan.channels and len(rows) == 1:
        claim = (
            w.say(
                f" The platform itself claims a ROAS of {w.ratio(first.platform_roas)}.",
                f" أما المنصة فتدّعي عائدًا قدره {w.ratio(first.platform_roas)}.",
            )
            if first.platform_roas
            else ""
        )
        return out(
            w.say(
                f"{w.name(first.channel)} cost {w.money(first.spend)} {days} and is credited with "
                f"{w.money(first.revenue)} and {first.orders:,.0f} orders: a ROAS of "
                f"{w.ratio(first.roas)}.{claim}",
                f"كلّفت {w.name(first.channel)} {w.money(first.spend)} {days}، ويُنسب إليها "
                f"{w.money(first.revenue)} و{first.orders:,.0f} طلبًا، أي عائد "
                f"{w.ratio(first.roas)}.{claim}",
            ),
            [
                Fact(
                    label=w.say(en, ar),
                    value=getattr(first, name),
                    previous=getattr(first.previous, name),
                    unit=unit,
                )
                for name, en, ar, unit in TOTALS
            ],
            "campaigns",
        )
    order = (
        w.say("lowest", "الأدنى") if plan.worst_first != low_is_good else w.say("highest", "الأعلى")
    )
    rest = "" if not plan.channels else w.say(" Then: ", " ثم: ")
    rest += "; ".join(
        f"{w.name(r.channel)} {w.show(plan.metric, getattr(r, plan.metric))}"
        for r in (rows[1:5] if plan.channels else [])
    )
    return out(
        w.say(
            f"{w.name(first.channel)} has the {order} {w.metric(plan.metric)} {days}: {value}.",
            f"{w.name(first.channel)} هي {order} في {w.metric(plan.metric)} {days}: {value}.",
        )
        + (f"{rest}." if rest else ""),
        facts,
        "campaigns",
    )
