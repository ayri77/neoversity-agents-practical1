# Схеми графів

Згенеровано `scripts/draw_graphs.py` через `graph.get_graph().draw_mermaid()`.

## ReAct-агент з підтвердженням видалення

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	guard(guard)
	tools(tools<hr/><small><em>__tools = run_query, describe_stats, detect_anomalies, linear_forecast, search_knowledge</em></small>)
	write_tools(write_tools<hr/><small><em>__interrupt = before
__tools = run_query, describe_stats, detect_anomalies, linear_forecast, search_knowledge, delete_records</em></small>)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	agent --> guard;
	guard -.-> __end__;
	guard -.-> tools;
	guard -.-> write_tools;
	tools --> agent;
	write_tools --> agent;
	classDef default fill:#f2f0ff,color:#1f1f1f,line-height:1.2
	classDef first fill:#ffffff,color:#1f1f1f
	classDef last fill:#bfb6fc,color:#1f1f1f
```

## Plan-and-Execute

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	executor(executor)
	replanner(replanner)
	responder(responder)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	executor --> replanner;
	planner -.-> executor;
	planner -.-> responder;
	replanner -.-> executor;
	replanner -.-> responder;
	responder --> __end__;
	classDef default fill:#f2f0ff,color:#1f1f1f,line-height:1.2
	classDef first fill:#ffffff,color:#1f1f1f
	classDef last fill:#bfb6fc,color:#1f1f1f
```
