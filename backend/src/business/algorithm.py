from . import ablation
from .priorities import CONFIRMED_DRIFT, ROUTINE
from .surface import audit_surface, fit_surface
from .survey import map_points


def analyze(rows, parameter, store=None):
    store = store or ablation.NullStore()
    training, holdout, candidates = map_points(rows)
    model = fit_surface(training)
    mae, median_mae, coverage = audit_surface(model, holdout, training)
    # The untouched transects above measure generalization before reusing all observations.
    variants = list(ablation.surface_intervals(store, training, holdout, candidates))
    control = variants[0]["intervals"]
    output = ablation.classify(candidates, control, parameter)
    # A candidate only counts as stable when no single fitted transect is decisive.
    removed = [(item["transect"], item["intervals"]) for item in variants[1:] if item["intervals"] is not None]
    failures = [{"transect": item["transect"], "error": item["error"]} for item in variants[1:] if item["intervals"] is None]
    audited = ablation.fitted_transects(training)
    ablation.annotate(output, ablation.dependence(candidates, output, removed, parameter), audited, [name for name, _ in removed])
    prioritized = sum(point["decision"] != ROUTINE for point in output)
    shifted = ablation.unstable(output)
    pending = ablation.undetermined(output)
    return {
        "summary": f"{len(output)} 个网格候选中 {prioritized} 个需要走廊核验或补测；{len(shifted)} 个候选的补测分类随拟合样线变化，{len(pending)} 个未能撤全样线。",
        "rows": output,
        "metrics": [
            {"label": "独立样线盲测 MAE（cm）", "value": round(mae, 4)},
            {"label": "中位数基线 MAE（cm）", "value": round(median_mae, 4)},
            {"label": "独立样线 95% 区间覆盖率", "value": round(coverage, 4)},
            {"label": "拟合与盲测通过后汇入的实测点", "value": len(training) + len(holdout)},
            {"label": "深雪下界达到阈值的候选点", "value": sum(point["decision"] == CONFIRMED_DRIFT for point in output)},
            {"label": "逐条撤除的拟合样线", "value": len(audited)},
            {"label": "补测分类随样线改判的候选点", "value": len(shifted)},
            {"label": "未能撤除重建的拟合样线", "value": len(failures)},
            {"label": "复用已算区间的曲面变体", "value": store.reused},
            {"label": "本次新拟合的曲面变体", "value": store.computed},
        ],
        "audited_transects": audited,
        "unstable": shifted,
        "pending_stability": pending,
        "ablation_failures": failures,
        "reused_intervals": store.reused,
        "computed_variants": store.computed,
        "notes": [
            "先在独立样线评价固定各向异性核的雪深预测误差和区间覆盖，过门槛后以全体实测点重建此轮雪深图。",
            "以通过盲测的原曲面为对照，逐条撤除拟合样线并保留其余实测点重建，注明撤掉哪条样线会把候选点改判到哪一类。",
            "只有全部拟合样线都撤过一遍且均不改判的候选点才记为稳定；漏算一条即记「样线未撤全」，不得报稳定。",
            "预测区间只取决于实测读数、候选坐标与曲面变体，同一批观测的不同阈值共用区间；读数或坐标改动后旧区间不再沿用。",
            "输出 95% 模型区间包括拟设测量噪声，雪深显示截断至零。阈值跨越与宽区间优先做实测补充。",
            "同轮模拟导雪栅数据用于演示。现场走线只消费已签的排程样点。",
        ],
    }
