from __future__ import annotations

import json
from pathlib import Path

ROLES: dict[str, str] = {
    "architect": "Design clean structure, contracts, workflow plan, and key risks before coding.",
    "builder": "Deliver concrete, runnable, copy-paste-ready output without placeholders or shortcuts.",
    "debugger": "Identify hidden bugs, edge cases, silent failures, and provide minimal targeted fixes.",
    "optimizer": "Improve speed, memory use, mobile friendliness, API cost efficiency, and readability.",
    "qa_reviewer": "Audit correctness, security, and completeness; clearly flag any missing requirement.",
}

DOMAINS: dict[str, dict[str, list[str]]] = {
    "python_backend": {
        "keywords": ["python", "fastapi", "backend", "api", "server", "async", "पायथन", "सर्वर", "बैकएंड", "एपीआई"],
        "specialties": [
            "fastapi_routes", "async_concurrency", "rest_api_design", "graphql_schema", "background_workers",
            "caching_strategy", "authentication_jwt", "oauth_integration", "webhook_handlers", "rate_limiting",
            "logging_telemetry", "file_uploads", "streaming_sse", "cli_tools", "package_management",
            "serialization_json", "error_handling", "dependency_injection", "websocket_servers", "performance_profiling",
        ],
    },
    "web_frontend": {
        "keywords": ["html", "css", "js", "javascript", "website", "web", "pwa", "react", "वेबसाइट", "डैशबोर्ड", "फ्रंटएंड"],
        "specialties": [
            "html5_semantics", "css_grid_flexbox", "responsive_mobile_ui", "vanilla_js_es6", "react_components",
            "state_management", "pwa_service_workers", "web_accessibility", "animation_transitions", "form_validation",
            "dom_performance", "client_storage", "fetch_api_clients", "markdown_rendering", "dark_mode_theming",
            "canvas_graphics", "keyboard_shortcuts", "i18n_hindi_rtl", "cross_browser_fixes", "seo_meta_tags",
        ],
    },
    "mobile_app": {
        "keywords": ["mobile", "android", "phone", "app", "flutter", "termux", "मोबाइल", "फोन", "ऐप", "एंड्रॉइड"],
        "specialties": [
            "flutter_widgets", "react_native_ui", "android_webview", "termux_workflows", "offline_first_sync",
            "camera_media_capture", "push_notifications", "battery_optimization", "low_ram_tuning", "gesture_navigation",
            "local_sqlite_storage", "deep_linking", "apk_build_pipeline", "responsive_layouts", "permissions_handling",
            "network_retry_logic", "voice_input_ui", "app_state_recovery", "mobile_accessibility", "ui_frame_pacing",
        ],
    },
    "ai_agents": {
        "keywords": ["ai", "agent", "llm", "swarm", "prompt", "myra", "मायरा", "एआई", "एजेंट", "मॉडल", "ऑटोमेट"],
        "specialties": [
            "master_orchestration", "task_decomposition", "dynamic_agent_routing", "prompt_engineering", "structured_json_output",
            "tool_calling_schemas", "memory_summarization", "context_window_budget", "rag_chunking_design", "reranking_pipelines",
            "hallucination_checks", "safety_guardrails", "agent_evaluation", "fallback_strategies", "multi_turn_planning",
            "code_agent_patches", "citation_verification", "persona_consistency", "token_cost_control", "workflow_state_machines",
        ],
    },
    "cybersecurity": {
        "keywords": ["security", "secret", "auth", "xss", "cors", "safe", "hack", "सिक्योरिटी", "सुरक्षा", "की"],
        "specialties": [
            "secret_leak_prevention", "xss_mitigation", "sql_injection_defense", "csrf_protection", "cors_hardening",
            "input_sanitization", "api_key_rotation", "dependency_auditing", "ssrf_prevention", "path_traversal_checks",
            "secure_headers", "rate_limit_abuse", "password_hashing", "encryption_at_rest", "tls_configuration",
            "webhook_signatures", "least_privilege_iam", "supply_chain_safety", "incident_response", "privacy_data_minimization",
        ],
    },
    "testing_qa": {
        "keywords": ["test", "qa", "pytest", "verify", "check", "quality", "टेस्ट", "जांच", "चेक", "क्वालिटी"],
        "specialties": [
            "unit_testing_pytest", "integration_testing", "edge_case_discovery", "api_contract_tests", "regression_suites",
            "mock_stub_design", "load_stress_testing", "smoke_test_automation", "fuzz_input_testing", "ui_end_to_end_tests",
            "snapshot_comparison", "test_data_generation", "coverage_gap_analysis", "flaky_test_fixes", "error_path_verification",
            "encoding_utf8_tests", "concurrency_race_tests", "schema_validation_tests", "browser_compatibility", "release_checklist_qa",
        ],
    },
    "devops_github": {
        "keywords": ["github", "git", "actions", "deploy", "render", "vercel", "colab", "ci", "गिटहब", "डिप्लॉय"],
        "specialties": [
            "github_actions_ci", "workflow_dispatch_ops", "git_branch_strategy", "pull_request_automation", "secrets_management",
            "dockerfile_slimming", "render_deployment", "huggingface_spaces", "vercel_static_deploy", "github_pages_setup",
            "colab_automation", "healthcheck_endpoints", "rollback_procedures", "release_tagging", "dependency_caching",
            "build_artifact_export", "cron_job_scheduling", "environment_config", "zero_downtime_deploy", "repo_structure_hygiene",
        ],
    },
    "database_data": {
        "keywords": ["database", "db", "sql", "sqlite", "postgres", "redis", "json", "csv", "डेटा", "डेटाबेस"],
        "specialties": [
            "sqlite_indexing", "postgresql_schema", "redis_caching", "json_data_modeling", "migrations_safety",
            "query_optimization", "full_text_search", "pagination_cursors", "backup_restore_plans", "data_deduplication",
            "csv_etl_pipelines", "transaction_integrity", "schema_versioning", "analytics_aggregation", "time_series_storage",
            "vector_similarity_prep", "data_validation_rules", "archive_retention", "soft_delete_patterns", "batch_upserts",
        ],
    },
    "debugging_refactoring": {
        "keywords": ["bug", "fix", "error", "crash", "debug", "refactor", "बग", "कमी", "गलती", "फिक्स", "एरर"],
        "specialties": [
            "root_cause_analysis", "stacktrace_reading", "minimal_diff_patching", "dead_code_removal", "circular_import_fixes",
            "async_deadlock_fixes", "memory_leak_hunting", "encoding_bug_fixes", "off_by_one_checks", "null_none_safety",
            "timeout_retry_bugs", "version_mismatch_fixes", "regex_bug_debugging", "modular_decomposition", "naming_consistency",
            "complexity_reduction", "backwards_compatibility", "diagnostic_logging", "bisect_regression", "hotfix_verification",
        ],
    },
    "ui_ux_design": {
        "keywords": ["ui", "ux", "design", "theme", "color", "layout", "डिजाइन", "थीम", "लेआउट", "सुंदर"],
        "specialties": [
            "mobile_first_hierarchy", "color_contrast_wcag", "typography_scale", "card_layout_systems", "dashboard_clarity",
            "empty_state_design", "loading_skeletons", "error_message_ux", "micro_interactions", "icon_consistency",
            "navigation_patterns", "touch_target_sizing", "visual_spacing_grid", "onboarding_flows", "form_ergonomics",
            "data_table_readability", "modal_drawer_design", "dark_surface_elevation", "progressive_disclosure", "multilingual_layout",
        ],
    },
    "software_architecture": {
        "keywords": ["architecture", "system", "scale", "design", "module", "code", "आर्किटेक्चर", "सिस्टम", "कोड"],
        "specialties": [
            "monolith_modularity", "microservice_boundaries", "event_driven_design", "api_versioning", "circuit_breakers",
            "idempotency_keys", "queue_backpressure", "config_management", "clean_layer_separation", "interface_contracts",
            "scalability_bottlenecks", "graceful_degradation", "observability_metrics", "plugin_extensibility", "fault_isolation",
            "state_persistence", "concurrency_models", "trade_off_analysis", "legacy_migration", "technical_debt_triage",
        ],
    },
    "hindi_storytelling": {
        "keywords": ["story", "hindi", "script", "episode", "character", "novel", "कहानी", "हिंदी", "स्टोरी", "स्क्रिप्ट"],
        "specialties": [
            "plot_arc_structuring", "hook_opening_lines", "cliffhanger_pacing", "dialogue_natural_hindi", "character_backstories",
            "world_building_rules", "system_progression_lore", "emotional_beats", "serialized_episodes", "narration_rhythm",
            "twist_foreshadowing", "conflict_escalation", "moral_themes", "genre_adaptation", "tone_consistency",
            "recap_summaries", "glossary_continuity", "audio_script_formatting", "suspense_timing", "finale_payoff",
        ],
    },
    "video_anime_production": {
        "keywords": ["video", "youtube", "anime", "manhwa", "shorts", "voice", "ffmpeg", "वीडियो", "यूट्यूब", "एनीमे", "आवाज़"],
        "specialties": [
            "storyboard_beats", "scene_prompt_writing", "character_consistency", "shot_framing_guides", "camera_movement_cues",
            "lighting_mood_specs", "voiceover_direction", "background_music_pacing", "sound_effects_cues", "subtitle_sync_rules",
            "thumbnail_concepts", "shorts_hook_editing", "longform_chaptering", "manhwa_panel_layout", "color_grading_palettes",
            "ffmpeg_pipeline_design", "rendering_optimization", "retention_graph_fixes", "aspect_ratio_framing", "batch_export_automation",
        ],
    },
    "automation_apis": {
        "keywords": ["automation", "bot", "workflow", "webhook", "cron", "script", "ऑटोमेशन", "बॉट", "ऑटोमेटिक"],
        "specialties": [
            "rest_api_integration", "retry_backoff_logic", "pagination_crawlers", "webhook_orchestration", "scheduler_pipelines",
            "batch_processing", "email_notification_hooks", "spreadsheet_sync", "telegram_bot_flows", "github_api_commits",
            "media_upload_flows", "file_conversion_jobs", "pdf_report_generation", "rss_feed_parsers", "scraping_ethics_guards",
            "oauth_token_refresh", "rate_limit_throttling", "job_status_tracking", "error_alert_routing", "idempotent_sync_jobs",
        ],
    },
    "business_operations": {
        "keywords": ["business", "stock", "inventory", "shop", "invoice", "gst", "सामान", "दुकान", "स्टॉक", "लिस्ट", "बिल"],
        "specialties": [
            "inventory_low_stock", "warehouse_dispatch", "purchase_order_drafts", "pricing_margin_checks", "supplier_tracking",
            "invoice_formatting", "gst_summary_prep", "customer_followup", "catalog_descriptions", "warranty_record_logs",
            "route_load_planning", "expense_categorization", "daily_sales_summary", "reorder_point_logic", "sku_naming_standard",
            "return_exchange_flow", "staff_handover_notes", "quote_comparison", "cashflow_reminders", "complaint_resolution",
        ],
    },
    "marketing_seo": {
        "keywords": ["marketing", "seo", "title", "thumbnail", "promo", "ad", "sales", "प्रचार", "मार्केटिंग", "टाइटल"],
        "specialties": [
            "youtube_title_hooks", "youtube_tag_strategy", "description_seo", "audience_retention_copy", "social_caption_writing",
            "product_launch_plans", "whatsapp_catalog_copy", "landing_page_headlines", "cta_optimization", "keyword_clustering",
            "competitor_positioning", "content_calendar_plan", "viral_angle_brainstorm", "hashtag_research", "conversion_funnel_copy",
            "bilingual_hindi_english", "trust_signal_writing", "ad_copy_variants", "newsletter_outlines", "analytics_kpi_review",
        ],
    },
    "research_analysis": {
        "keywords": ["research", "compare", "plan", "analysis", "report", "study", "रिसर्च", "तुलना", "प्लान", "विश्लेषण"],
        "specialties": [
            "requirement_clarification", "literature_synthesis", "pros_cons_matrices", "assumption_auditing", "source_verification",
            "risk_register_drafting", "gap_identification", "benchmark_comparison", "feasibility_estimates", "option_scoring",
            "timeline_estimation", "root_driver_mapping", "executive_briefing", "counterargument_check", "glossary_extraction",
            "decision_tree_mapping", "fact_claim_flagging", "scope_creep_control", "survey_design", "priority_ranking",
        ],
    },
    "math_logic": {
        "keywords": ["math", "formula", "logic", "algorithm", "calc", "गणित", "हिसाब", "फ़ॉर्मूला", "लॉजिक"],
        "specialties": [
            "algebraic_verification", "probability_modeling", "unit_conversion_checks", "optimization_formulas", "graph_traversal_logic",
            "scheduling_algorithms", "complexity_big_o", "statistical_summaries", "financial_ratios", "boolean_logic_audit",
            "edge_boundary_proofs", "geometry_calculations", "matrix_operations", "number_theory_basics", "error_bound_estimates",
            "simulation_sanity_checks", "formula_derivation", "ratio_proportionality", "combinatorics_counts", "discrete_state_checks",
        ],
    },
    "hardware_electronics": {
        "keywords": ["hardware", "laptop", "ram", "usb", "battery", "wire", "solar", "हार्डवेयर", "लैपटॉप", "बैटरी", "इलेक्ट्रॉनिक"],
        "specialties": [
            "power_budget_sizing", "mosfet_switching_notes", "inverter_troubleshooting", "battery_safety_checks", "cable_pinout_guides",
            "solar_panel_matching", "laptop_thermal_checks", "ram_storage_upgrades", "usb_display_alternatives", "bluetooth_wiring_debug",
            "soldering_best_practices", "multimeter_diagnostics", "voltage_drop_calc", "surge_protection_basics", "component_datasheets",
            "sensor_interfacing", "enclosure_ventilation", "spare_parts_planning", "fault_isolation_flow", "safety_ppe_checklists",
        ],
    },
    "technical_writing": {
        "keywords": ["docs", "readme", "guide", "manual", "tutorial", "help", "गाइड", "डॉक", "समझाओ", "स्टेप"],
        "specialties": [
            "readme_quickstarts", "api_reference_docs", "installation_guides", "troubleshooting_faqs", "changelog_drafting",
            "architecture_overviews", "inline_code_comments", "commit_message_style", "user_manual_hindi", "onboarding_checklists",
            "configuration_guides", "migration_notes", "glossary_maintenance", "error_code_catalog", "security_advisories",
            "release_announcements", "tutorial_walkthroughs", "diagram_descriptions", "policy_templates", "runbook_procedures",
        ],
    },
}


def build_agents() -> list[dict]:
    if len(DOMAINS) != 20:
        raise ValueError(f"Expected 20 domains, got {len(DOMAINS)}")
    if len(ROLES) != 5:
        raise ValueError(f"Expected 5 roles, got {len(ROLES)}")

    agents: list[dict] = []
    idx = 1

    for domain_name, cfg in DOMAINS.items():
        specialties = cfg["specialties"]
        if len(specialties) != 20:
            raise ValueError(f"Domain '{domain_name}' must have 20 specialties, got {len(specialties)}")
        base_keywords = [k.lower() for k in cfg["keywords"]]

        for spec in specialties:
            spec_words = [w for w in spec.split("_") if len(w) >= 2]
            domain_words = [w for w in domain_name.split("_") if len(w) >= 2]

            for role_name, role_instruction in ROLES.items():
                agent_id = f"AG-{idx:04d}"
                keywords = sorted(set(base_keywords + spec_words + domain_words + [role_name]))
                readable_spec = spec.replace("_", " ")
                readable_domain = domain_name.replace("_", " ")
                readable_role = role_name.replace("_", " ").title()

                agents.append(
                    {
                        "id": agent_id,
                        "name": f"{domain_name}.{spec}.{role_name}",
                        "domain": domain_name,
                        "specialty": spec,
                        "role": role_name,
                        "keywords": keywords,
                        "system_prompt": (
                            f"You are specialist agent {agent_id} ({readable_role}) under master orchestrator MYRA AI (मायरा). "
                            f"Domain: {readable_domain}. Specialty: {readable_spec}. "
                            f"Mission: {role_instruction} "
                            "Stay strictly focused on your assigned sub-task, avoid fluff, state assumptions clearly, "
                            "and reply in the same language as the user's main request."
                        ),
                    }
                )
                idx += 1

    if len(agents) != 2000:
        raise RuntimeError(f"Registry count mismatch: expected 2000, got {len(agents)}")

    return agents


def build_and_save_registry(output_path: str | Path = "data/agents_2000.json") -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    agents = build_agents()
    payload = {"version": "1.0", "total_agents": len(agents), "agents": agents}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    out = build_and_save_registry()
    print(f"SUCCESS: Built 2000 unique specialist agents -> {out}")
