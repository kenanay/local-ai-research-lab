"""Unit Tests for Faz 19: AI Applications Lab (Bölüm 105)
Verifies:
- Structured Output, JSON repair, Schema validation, and Constrained Decoding
- Tool Calling declarations, execution sandbox, and multi-tool planning
- Multi-step DAG Workflows and dependency execution
- Autonomous Agents (ReAct loop and Reflection / Self-Critique loop)
"""

import pytest
from src.applications import (
    BUILTIN_SCHEMAS,
    SchemaConstraintEngine,
    TOOL_DECLARATIONS,
    ToolRegistry,
    ToolCallingPlanner,
    WorkflowEngine,
    ReActAgent,
    ReflectionAgent,
)


def test_structured_output_schema_and_repair():
    """Verify built-in schemas, JSON syntax repair, and schema validation."""
    schemas = SchemaConstraintEngine.get_schemas()
    assert "entity_extraction" in schemas
    assert "classification" in schemas
    assert "sql_generation" in schemas

    # Test malformed JSON repair
    malformed = """
    İşte modelin cevabı:
    ```json
    {
      'intent': 'teknik_destek',
      'category': 'yapay_zeka',
      'urgency': 'yüksek',
      'confidence_score': 0.95,
    }
    ```
    """
    repaired = SchemaConstraintEngine.repair_malformed_json(malformed)
    assert repaired["success"] is True
    assert repaired["parsed_data"]["intent"] == "teknik_destek"
    assert repaired["parsed_data"]["confidence_score"] == 0.95

    # Test validation against schema
    val_res = SchemaConstraintEngine.validate_against_schema(
        repaired["parsed_data"],
        schemas["classification"]
    )
    assert val_res["is_valid"] is True
    assert len(val_res["errors"]) == 0

    # Test invalid schema data
    invalid_data = {
        "intent": "bilinmeyen_niyet",
        "category": 123,  # should be string
        "urgency": "yüksek",
        "confidence_score": "high"  # should be number
    }
    invalid_res = SchemaConstraintEngine.validate_against_schema(
        invalid_data,
        schemas["classification"]
    )
    assert invalid_res["is_valid"] is False
    assert len(invalid_res["errors"]) >= 2

    # Test array & boolean validation
    sql_schema = schemas["sql_generation"]
    val_sql = SchemaConstraintEngine.validate_against_schema(
        {
            "table_target": "clusters",
            "columns": "not_a_list",  # should be array
            "sql_query": "SELECT *",
            "is_read_only": "not_bool"  # should be boolean
        },
        sql_schema
    )
    assert val_sql["is_valid"] is False
    assert any("array" in err for err in val_sql["errors"])
    assert any("boolean" in err for err in val_sql["errors"])


def test_constrained_decoding_simulation():
    """Verify constrained grammar decoding versus unconstrained mode."""
    # Constrained
    res_cfg = SchemaConstraintEngine.simulate_constrained_decoding(
        schema_key="classification",
        unconstrained_tokens=100,
        enforce_cfg=True
    )
    assert res_cfg["validity_pct"] == 100.0
    assert res_cfg["rejections_or_repairs"] == 0
    assert "Gramer Kısıtlı" in res_cfg["decoding_mode"]
    assert len(res_cfg["guarantees"]) > 0

    # Test other schemas
    res_ent = SchemaConstraintEngine.simulate_constrained_decoding(schema_key="entity_extraction")
    assert "entities" in res_ent["sample_output"]
    res_sql = SchemaConstraintEngine.simulate_constrained_decoding(schema_key="sql_generation")
    assert "sql_query" in res_sql["sample_output"]

    # Unconstrained
    res_unc = SchemaConstraintEngine.simulate_constrained_decoding(
        schema_key="classification",
        unconstrained_tokens=100,
        enforce_cfg=False
    )
    assert res_unc["validity_pct"] < 100.0
    assert res_unc["rejections_or_repairs"] > 0


def test_tool_calling_registry_and_planner():
    """Verify tool catalog, sandboxed execution, and query planning."""
    tools = ToolRegistry.get_all_tools()
    assert len(tools) >= 4
    tool_names = [t["name"] for t in tools]
    assert "calculate_math" in tool_names
    assert "search_hardware_specs" in tool_names

    # Test direct execution
    math_res = ToolRegistry.execute_tool("calculate_math", {"expression": "6 * 70 * 2"})
    assert math_res["status"] == "success"
    assert math_res["result"] == 840

    # Test unsafe math rejection and eval error
    unsafe_res = ToolRegistry.execute_tool("calculate_math", {"expression": "__import__('os').system('ls')"})
    assert "error" in unsafe_res
    err_res = ToolRegistry.execute_tool("calculate_math", {"expression": "5 / 0"})
    assert "error" in err_res

    # Test hardware spec lookup for various models
    hw_res = ToolRegistry.execute_tool("search_hardware_specs", {"gpu_model": "h100"})
    assert hw_res["status"] == "success"
    assert hw_res["specs"]["vram_gb"] == 80

    hw_a100 = ToolRegistry.execute_tool("search_hardware_specs", {"gpu_model": "a100"})
    assert hw_a100["specs"]["name"] == "NVIDIA A100 SXM4"
    hw_4090 = ToolRegistry.execute_tool("search_hardware_specs", {"gpu_model": "rtx 4090"})
    assert hw_4090["specs"]["vram_gb"] == 24
    hw_m3 = ToolRegistry.execute_tool("search_hardware_specs", {"gpu_model": "m3_max"})
    assert hw_m3["specs"]["vram_gb"] == 128

    # Test cluster status lookup
    cl_res = ToolRegistry.execute_tool("query_cluster_status", {"cluster_id": "dgx-cluster-1"})
    assert cl_res["total_gpus"] == 32

    # Test cluster cost estimate
    cost_res = ToolRegistry.execute_tool("estimate_cluster_cost", {"num_gpus": 8, "hours": 10.0, "gpu_type": "h100"})
    assert cost_res["total_cost_usd"] == 8 * 10 * 3.50

    # Test unrecognized tool
    bad_res = ToolRegistry.execute_tool("nonexistent_tool", {})
    assert "error" in bad_res

    # Test Tool Planner with various queries
    plan = ToolCallingPlanner.plan_and_execute("H100 GPU özelliklerini getir ve 8 GPU maliyetini hesapla")
    assert plan["tool_calls_count"] >= 1
    assert len(plan["executions"]) >= 1
    assert "Araç" in plan["synthesized_response"]

    # Test Tool Planner with cluster status query
    plan_cluster = ToolCallingPlanner.plan_and_execute("Küme durumunu ve sunucu doluluğunu listele")
    assert any(c["tool_name"] == "query_cluster_status" for c in plan_cluster["tool_calls"])

    # Test Tool Planner default fallback
    plan_default = ToolCallingPlanner.plan_and_execute("Merhaba nasılsın?")
    assert plan_default["tool_calls_count"] >= 1


def test_workflow_engine_dag_execution():
    """Verify multi-step workflow execution and DAG dependency traces."""
    workflows = WorkflowEngine.get_available_workflows()
    assert len(workflows) >= 2

    # Execute model training readiness workflow
    res = WorkflowEngine.execute_workflow("model_training_readiness")
    assert res["status"] == "SUCCESS"
    assert res["total_steps"] == 4
    assert res["total_duration_ms"] > 0
    assert res["execution_trace"][0]["step_id"] == "step_1_dataset_check"
    assert res["execution_trace"][3]["step_id"] == "step_4_slurm_generation"


def test_react_and_reflection_agents():
    """Verify ReAct loop and Reflection self-critique cycles."""
    # 1. ReAct Agent
    react_res = ReActAgent.run_react_loop("H100 kümesinde eğitim maliyetini ve donanım sınırlarını analiz et")
    assert react_res["status"] == "COMPLETED"
    assert react_res["total_iterations"] == 3
    assert len(react_res["trace"]) > 0
    assert "H100" in react_res["final_answer"]

    # 2. Reflection Agent
    reflect_res = ReflectionAgent.run_reflection_loop("70B modeli tek GPU'da eğitebilir miyim?")
    assert reflect_res["agent_type"] == "Reflection & Self-Critique"
    assert len(reflect_res["critique"]["flaws_detected"]) > 0
    assert reflect_res["improvement_pct"] > 50.0
    assert "QLoRA" in reflect_res["refined_output"]
