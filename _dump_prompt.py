"""输出 002668 传给 LLM 的完整 context dict 和 prompt"""
import sys, json, time, os
sys.path.insert(0, r'D:\【指标100】通达信《专业研究版》773\【指标100】通达信《专业研究版》773\PYPlugins\user')
os.chdir(r'D:\股神养成plan\daily_stock_analysis')

from data_provider.realtime_types import ChipDistribution, UnifiedRealtimeQuote, RealtimeSource
from src.core.pipeline import StockAnalysisPipeline, _to_float, _to_int

code = '002668'
stock_name = 'TCL智家'

# ── 阶段1: 实时行情 ──
snapshot, more_info = StockAnalysisPipeline._fetch_tdx_snapshot(code)

realtime_quote = UnifiedRealtimeQuote(
    code=code, name=stock_name, source=RealtimeSource.FALLBACK,
    price=_to_float(snapshot.get('Now')),
    change_pct=_to_float(snapshot.get('Zangsu')),
    open_price=_to_float(snapshot.get('Open')),
    high=_to_float(snapshot.get('Max')),
    low=_to_float(snapshot.get('Min')),
    pre_close=_to_float(snapshot.get('LastClose')),
    volume=_to_int(snapshot.get('Volume')),
    turnover_rate=_to_float(more_info.get('fHSL')) if more_info else None,
    pe_ratio=_to_float(more_info.get('DynaPE')) if more_info else None,
    pb_ratio=_to_float(more_info.get('PB_MRQ')) if more_info else None,
    total_mv=_to_float(more_info.get('Zsz')) if more_info else None,
    circ_mv=_to_float(more_info.get('Ltsz')) if more_info else None,
)

# ── 阶段2: 筹码分布 ──
chip_data = StockAnalysisPipeline._fetch_tdx_chip_distribution(code, stock_name)

# ── 构建 enhanced_context（模拟 _enhance_context 的输出）──
enhanced = {}
if realtime_quote:
    enhanced['realtime'] = {
        'name': realtime_quote.name,
        'price': realtime_quote.price,
        'change_pct': realtime_quote.change_pct,
        'volume_ratio': None,
        'volume_ratio_desc': '无数据',
        'turnover_rate': realtime_quote.turnover_rate,
        'pe_ratio': realtime_quote.pe_ratio,
        'pb_ratio': realtime_quote.pb_ratio,
        'total_mv': realtime_quote.total_mv,
        'circ_mv': realtime_quote.circ_mv,
        'source': 'tdx',
    }

if chip_data:
    current_price = realtime_quote.price if realtime_quote else 0
    enhanced['chip'] = {
        'profit_ratio': chip_data.profit_ratio,
        'avg_cost': chip_data.avg_cost,
        'concentration_90': chip_data.concentration_90,
        'concentration_70': chip_data.concentration_70,
        'chip_status': chip_data.get_chip_status(current_price or 0),
    }

print("=" * 60)
print("传给 LLM 的 JSON 数据 (enhanced_context 核心字段)")
print("=" * 60)
print(json.dumps(enhanced, ensure_ascii=False, indent=2, default=str))

# ── 获取 DB 的 today/趋势数据 ──
from src.storage import get_db
from src.config import get_config
config = get_config()
db = get_db()
ctx = db.get_analysis_context(code)

# 趋势
from src.stock_analyzer import StockTrendAnalyzer
from src.services.history_loader import get_frozen_target_date
from data_provider.base import normalize_stock_code
from src.core.trading_calendar import get_market_for_stock

mkt = get_market_for_stock(normalize_stock_code(code))
target = get_frozen_target_date()
days = 90 if mkt == 'cn' else 180
from data_provider import DataFetcherManager
fetcher = DataFetcherManager()
df_raw, _ = fetcher.get_daily_data(code, days=days)
trend = StockTrendAnalyzer().analyze(df_raw, code)

enhanced['trend_analysis'] = {
    'trend_status': trend.trend_status.value,
    'ma_alignment': trend.ma_alignment,
    'trend_strength': trend.trend_strength,
    'bias_ma5': trend.bias_ma5,
    'bias_ma10': trend.bias_ma10,
    'volume_status': trend.volume_status.value,
    'volume_trend': trend.volume_trend,
    'buy_signal': trend.buy_signal.value,
    'signal_score': trend.signal_score,
    'signal_reasons': trend.signal_reasons,
    'risk_factors': trend.risk_factors,
}

if ctx:
    enhanced['today'] = ctx.get('today', {})
    enhanced['ma_status'] = ctx.get('ma_status', '')
    enhanced['date'] = ctx.get('date', '')

print()
print("=" * 60)
print("完整 context (传给 analyzer.analyze() 的 dict)")
print("=" * 60)

# 构建完整 context
full_context = {
    'code': code,
    'stock_name': stock_name,
    'date': enhanced.get('date', '2026-06-30'),
    'today': enhanced.get('today', {}),
    'ma_status': enhanced.get('ma_status', ''),
    'realtime': enhanced.get('realtime', {}),
    'chip': enhanced.get('chip', {}),
    'trend_analysis': enhanced.get('trend_analysis', {}),
    'fundamental_context': None,
    'market_phase_context': None,
}
print(json.dumps(full_context, ensure_ascii=False, indent=2, default=str))

# ── 生成 system prompt ──
print()
print("=" * 60)
print("System Prompt (角色设定 + JSON Schema + 评分标准)")
print("=" * 60)

from src.analyzer import GeminiAnalyzer
from src.core.trading_calendar import get_market_for_stock
from data_provider.base import normalize_stock_code

analyzer = GeminiAnalyzer(config)
mkt = get_market_for_stock(normalize_stock_code(code))
system_prompt = analyzer._get_analysis_system_prompt("zh", stock_code=code)
print(system_prompt)
print()
print(f"[System Prompt 总长度: {len(system_prompt)} 字符]")

# ── 生成 user prompt ──
print()
print("=" * 60)
print("User Prompt (传给 deepseek-v4-pro 的文本)")
print("=" * 60)

prompt = analyzer._format_prompt(full_context, stock_name)
print(prompt)
print()
print(f"[User Prompt 总长度: {len(prompt)} 字符]")
