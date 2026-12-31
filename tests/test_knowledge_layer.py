"""
Regression tests for the P-101 knowledge layer.

Run from the project folder:   python -m pytest -q     (or)   python -m unittest discover -s tests
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx  # noqa: E402

import main as cli  # noqa: E402
from diagnostic_engine import classify, compare_state, default_graph, diagnose_fault  # noqa: E402
from graph_builder import (_literal, build_graph, export_json, export_turtle, in_neighbors,  # noqa: E402
                           load_json, nodes_of_type, out_neighbors, validate_graph)
from knowledge_base import PUMP_KB  # noqa: E402
from llm_context import build_llm_context, retrieve_subgraph  # noqa: E402
from ontology import NodeType, Relation, State, symptom_id  # noqa: E402
from physics import (G, compute_virtual_signals, pump_curve_head_m, runout_flow_m3h,  # noqa: E402
                     water_density, water_vapor_pressure_bar)
from reference_doc import write_reference  # noqa: E402
from scenarios import BASELINE, SCENARIOS  # noqa: E402


def _scenario(name: str):
    return next(s for s in SCENARIOS if s.name == name)


def _pump_params() -> dict:
    g = default_graph()
    return g.nodes[g.graph["primary_equipment"]]["parameters"]


def _bar_per_m(temp_c: float = 30.0) -> float:
    return water_density(temp_c) * G / 1e5


class TestPhysics(unittest.TestCase):
    def test_vapor_pressure_matches_steam_tables(self):
        # IAPWS steam-table values (bar): 20 C 0.02339, 60 C 0.1995, 100 C 1.01325
        self.assertAlmostEqual(water_vapor_pressure_bar(20), 0.02339, delta=0.0005)
        self.assertAlmostEqual(water_vapor_pressure_bar(60), 0.1995, delta=0.002)
        self.assertAlmostEqual(water_vapor_pressure_bar(100), 1.01325, delta=0.005)

    def test_water_density(self):
        self.assertAlmostEqual(water_density(4), 1000.0, delta=0.1)
        self.assertAlmostEqual(water_density(30), 995.65, delta=0.2)

    def test_pump_curve_passes_through_design_points(self):
        self.assertEqual(pump_curve_head_m(0, 60, 100, 50), 60)
        self.assertAlmostEqual(pump_curve_head_m(100, 60, 100, 50), 50)

    def test_baseline_is_at_duty_point(self):
        params = default_graph().nodes["P-101"]["parameters"]
        v = compute_virtual_signals(BASELINE, params)
        self.assertAlmostEqual(v["head_ratio"], 1.0, delta=0.01)
        self.assertGreater(v["npsh_margin"], 3.0)

    def test_hotter_fluid_reduces_npsh_margin(self):
        params = default_graph().nodes["P-101"]["parameters"]
        cold = compute_virtual_signals({**BASELINE, "fluid_temperature": 30}, params)["npsh_margin"]
        hot = compute_virtual_signals({**BASELINE, "fluid_temperature": 85}, params)["npsh_margin"]
        self.assertLess(hot, cold)


class TestGraph(unittest.TestCase):
    def setUp(self):
        self.g = build_graph()

    def test_graph_is_valid_against_ontology(self):
        self.assertEqual(validate_graph(self.g), [])

    def test_every_failure_mode_has_cause_symptom_location_action(self):
        for fm in nodes_of_type(self.g, NodeType.FAILURE_MODE):
            rels = {r for _, _, r in self.g.out_edges(fm, data="relation")}
            self.assertTrue({Relation.MANIFESTS_AS.value, Relation.OCCURS_IN.value,
                             Relation.MITIGATED_BY.value} <= rels, fm)
            self.assertTrue(any(r == Relation.CAUSES.value for _, _, r in self.g.in_edges(fm, data="relation")), fm)

    def test_asset_paths_are_hierarchical(self):
        self.assertEqual(self.g.nodes["P-101.BRG-DE"]["asset_path"], "Plant1/Utilities/CoolingWater/P-101/BRG-DE")
        self.assertEqual(self.g.nodes["TT-101"]["asset_path"], "Plant1/Utilities/CoolingWater/P-101/BRG-DE/TT-101")

    def test_validation_catches_schema_violation(self):
        bad = self.g.copy()
        bad.add_edge("FT-101", "FM-CAVITATION", relation=Relation.CAUSES.value)  # a sensor cannot cause a failure
        self.assertTrue(any("domain" in p for p in validate_graph(bad)))

    def test_validation_catches_propagation_cycle(self):
        bad = self.g.copy()
        bad.add_edge("FM-SEAL-LEAK", "FM-DRY-RUN", relation=Relation.PROPAGATES_TO.value)
        self.assertTrue(any("cycle" in p for p in validate_graph(bad)))

    def test_json_round_trip_is_lossless(self):
        with tempfile.TemporaryDirectory() as tmp:
            g2 = load_json(export_json(self.g, Path(tmp) / "g.json"))
        self.assertTrue(nx.utils.graphs_equal(self.g, g2))

    def test_turtle_export_parses(self):
        try:
            import rdflib
        except ImportError:
            self.skipTest("rdflib not installed")
        with tempfile.TemporaryDirectory() as tmp:
            path = export_turtle(self.g, Path(tmp) / "g.ttl")
            rdf = rdflib.Graph().parse(path, format="turtle")
        self.assertGreater(len(rdf), self.g.number_of_edges())


class TestStateLogic(unittest.TestCase):
    def test_classify_bands(self):
        limits = {"lo_lo": 10, "lo": 70, "hi": 120, "hi_hi": 135}
        self.assertEqual(classify(5, limits), State.LOW_LOW)
        self.assertEqual(classify(50, limits), State.LOW)
        self.assertEqual(classify(70, limits), State.NORMAL)   # limit itself is still normal
        self.assertEqual(classify(120, limits), State.NORMAL)
        self.assertEqual(classify(130, limits), State.HIGH)
        self.assertEqual(classify(140, limits), State.HIGH_HIGH)

    def test_compare_state(self):
        self.assertEqual(compare_state(State.LOW, State.LOW_LOW), "MATCH")
        self.assertEqual(compare_state(State.LOW_LOW, State.LOW), "ABSENT")
        self.assertEqual(compare_state(State.LOW, State.NORMAL), "ABSENT")
        self.assertEqual(compare_state(State.LOW, State.HIGH), "CONTRADICTS")
        self.assertEqual(compare_state(State.NORMAL, State.HIGH), "CONTRADICTS")
        self.assertEqual(compare_state(State.HIGH, None), "UNKNOWN")


class TestDiagnosis(unittest.TestCase):
    def test_all_scenarios(self):
        for s in SCENARIOS:
            with self.subTest(s.name):
                r = diagnose_fault(s.sensor_states)
                self.assertEqual(r["status"], s.expected_status)
                primary = next((d for d in r["diagnoses"] if d["role"] == "PRIMARY"), None)
                self.assertEqual(primary["id"] if primary else None, s.expected_primary)
                if s.expected_root_cause:
                    self.assertEqual(primary["root_causes"][0]["id"], s.expected_root_cause)
                secondary = {d["id"] for d in r["diagnoses"] if d["role"] == "SECONDARY"}
                self.assertEqual(secondary, set(s.expected_secondary))
                json.dumps(r)  # result must be JSON-serialisable

    def test_deadhead_physics_current_drops(self):
        """Closed discharge must NOT be diagnosed as overload: centrifugal pump power is minimum at shut-off."""
        s = next(s for s in SCENARIOS if s.name == "deadhead_closed_discharge")
        r = diagnose_fault(s.sensor_states)
        self.assertEqual(r["observations"]["motor_current"]["state"], "LOW")
        self.assertIn("FM-OVERLOAD", {x["id"] for x in r["ruled_out"]})

    def test_hot_fluid_cavitation_found_only_through_physics(self):
        s = next(s for s in SCENARIOS if s.name == "cavitation_hot_fluid")
        r = diagnose_fault(s.sensor_states)
        self.assertEqual(r["observations"]["suction_pressure"]["state"], "NORMAL")
        self.assertEqual(r["observations"]["npsh_margin"]["state"], "LOW_LOW")
        self.assertEqual(r["observations"]["npsh_margin"]["source"], "derived")

    def test_secondary_failure_links_to_upstream(self):
        s = next(s for s in SCENARIOS if s.name == "misalignment_with_bearing_distress")
        bearing = next(d for d in diagnose_fault(s.sensor_states)["diagnoses"] if d["id"] == "FM-BEARING")
        self.assertEqual(bearing["explained_by"], ["FM-MISALIGNMENT"])
        self.assertEqual(bearing["root_causes"][0]["status"], "ACTIVE_FAILURE_MODE")

    def test_inputs_by_tag_and_state_are_equivalent(self):
        by_key = diagnose_fault({"seal_leak": 1, "seal_chamber_temperature": 76})
        by_tag = diagnose_fault({"LS-101": "ACTIVE", "TT-104": "HIGH"})
        self.assertEqual([d["id"] for d in by_key["diagnoses"]], [d["id"] for d in by_tag["diagnoses"]])

    def test_bad_inputs_are_reported_not_fatal(self):
        r = diagnose_fault({**BASELINE, "unknown_sensor": 5, "flow": "garbage", "radial_vibration": float("nan")})
        self.assertEqual(r["unknown_inputs"], ["unknown_sensor"])
        self.assertTrue(any("flow" in w for w in r["warnings"]))
        self.assertNotIn("flow", r["observations"])

    def test_empty_input(self):
        self.assertEqual(diagnose_fault({})["status"], "INSUFFICIENT_DATA")

    def test_all_nan_input(self):
        r = diagnose_fault({"flow": float("nan"), "suction_pressure": float("nan"), "motor_current": float("nan")})
        self.assertEqual(r["status"], "INSUFFICIENT_DATA")
        self.assertEqual(r["diagnoses"], [])

    def test_abnormal_but_unexplained(self):
        r = diagnose_fault({**BASELINE, "motor_winding_temperature": 150})  # hot winding, current normal
        self.assertEqual(r["status"], "ABNORMAL_UNEXPLAINED")

    def test_missing_key_symptom_is_flagged(self):
        r = diagnose_fault({"radial_vibration": 6.0})
        bearing = next(d for d in r["diagnoses"] if d["id"] == "FM-BEARING")
        self.assertIn("DE bearing temperature HIGH", bearing["unconfirmed_key_symptoms"])


class TestLLMContext(unittest.TestCase):
    def test_context_is_grounded_and_cites_nodes(self):
        s = next(s for s in SCENARIOS if s.name == "cavitation_clogged_strainer")
        r = diagnose_fault(s.sensor_states)
        ctx = build_llm_context(r)
        for must in ("[FM-CAVITATION]", "[RC-STRAINER-CLOGGED]", "[PDT-100]", "Use ONLY the facts", "# TASK"):
            self.assertIn(must, ctx)
        sub = retrieve_subgraph(r)
        self.assertIn("STR-100", sub)
        self.assertNotIn("FM-OVERLOAD", sub)  # retrieval is focused on the diagnosis


class TestRunout(unittest.TestCase):
    """Beyond the H-Q curve's run-out flow the curve head is <= 0, so a head ratio is meaningless."""

    def setUp(self):
        g = default_graph()
        self.params = g.nodes[g.graph["primary_equipment"]]["parameters"]
        p = self.params
        self.runout = runout_flow_m3h(p["shutoff_head_m"], p["rated_flow_m3h"], p["rated_head_m"])

    def test_runout_flow_is_where_curve_head_is_zero(self):
        p = self.params
        head = pump_curve_head_m(self.runout, p["shutoff_head_m"], p["rated_flow_m3h"], p["rated_head_m"])
        self.assertAlmostEqual(head, 0.0, places=6)

    def test_no_head_ratio_near_or_beyond_runout(self):
        for q in (0.96 * self.runout, self.runout, 1.2 * self.runout):
            v = compute_virtual_signals({"flow": q, "suction_pressure": 1.5, "discharge_pressure": 2.0}, self.params)
            self.assertNotIn("head_ratio", v)
            self.assertIn("npsh_margin", v)  # NPSH is still meaningful

    def test_implausible_flow_is_flagged_not_diagnosed_as_low_head(self):
        r = diagnose_fault({"flow": 1.2 * self.runout, "suction_pressure": 1.5, "discharge_pressure": 2.0,
                            "motor_current": 20})
        self.assertNotIn("head_ratio", r["derived_quantities"])
        self.assertTrue(any("run-out" in w for w in r["warnings"]))


class TestEngineeringConsistency(unittest.TestCase):
    """Second-pass engineering review of the knowledge base (each test guards a fixed error)."""

    def _deadhead(self, p_s: float) -> dict:
        p = _pump_params()
        p_d = p_s + p["shutoff_head_m"] * _bar_per_m()  # shut-off: full shut-off head at ~zero flow
        return diagnose_fault({**BASELINE, "suction_pressure": p_s, "discharge_pressure": p_d, "flow": 3.0,
                               "motor_current": 18.0, "seal_chamber_temperature": 78.0})

    def test_deadhead_found_at_low_but_normal_suction_pressure(self):
        # At 1.0-1.2 bar(a) suction (inside the NORMAL band) shut-off discharge pressure stays below the 7.2 bar(a)
        # HIGH limit. Deadheading used to need discharge pressure HIGH as a key symptom and was missed entirely.
        for p_s in (1.0, 1.2, 1.6):
            with self.subTest(p_s=p_s):
                r = self._deadhead(p_s)
                self.assertEqual(r["status"], "FAULT_DETECTED")
                self.assertEqual(r["diagnoses"][0]["id"], "FM-DEADHEAD")

    def test_failed_flow_transmitter_is_not_deadheading(self):
        # Zero flow reading while the pump develops its normal duty head: head ratio < 1 rules deadheading out.
        # Motor current is left out here; with a loaded motor the flow reading is rejected outright (next test).
        readings = {k: v for k, v in BASELINE.items() if k != "motor_current"}
        r = diagnose_fault({**readings, "flow": 0.0})
        self.assertIn("FM-DEADHEAD", {x["id"] for x in r["ruled_out"]})

    def test_failed_flow_transmitter_is_not_impeller_wear(self):
        # ~Zero flow with normal motor current contradicts the power-flow relation (power is minimum at shut-off).
        # The head ratio against the 60 m shut-off head used to read LOW and give impeller wear at 0.90.
        for readings in ({**BASELINE, "flow": 0.0}, {**BASELINE, "flow": 5.0}, {"FT-101": "LL", "IT-101": "NORMAL"}):
            with self.subTest(readings=readings):
                r = diagnose_fault(readings)
                self.assertEqual(r["status"], "ABNORMAL_UNEXPLAINED")
                self.assertEqual(r["diagnoses"], [])
                self.assertNotIn("head_ratio", r["derived_quantities"])
                self.assertTrue(any("check the flow transmitter FT-101" in w for w in r["warnings"]))

    def test_root_cause_evidence_never_contradicts_its_failure_modes(self):
        # A root cause's own evidence must not oppose a symptom of a failure mode it causes, e.g. run-out
        # (flow HIGH) causing cavitation must not be penalised by a cavitation "flow LOW" symptom.
        g = default_graph()
        for rc in nodes_of_type(g, NodeType.ROOT_CAUSE):
            evidence = {g.nodes[s]["key"]: State(g.nodes[s]["state"]) for s in out_neighbors(g, rc, Relation.EVIDENCED_BY)}
            for fm in out_neighbors(g, rc, Relation.CAUSES):
                for sym in out_neighbors(g, fm, Relation.MANIFESTS_AS):
                    key, state = g.nodes[sym]["key"], State(g.nodes[sym]["state"])
                    if key in evidence:
                        self.assertNotEqual(compare_state(state, evidence[key]), "CONTRADICTS", f"{rc} vs {fm} on {key}")

    def test_runout_cavitation_traced_to_runout(self):
        q, p_s = 150.0, 0.6
        p = _pump_params()
        p_d = p_s + pump_curve_head_m(q, p["shutoff_head_m"], p["rated_flow_m3h"], p["rated_head_m"]) * _bar_per_m()
        r = diagnose_fault({**BASELINE, "suction_pressure": p_s, "discharge_pressure": p_d, "flow": q,
                            "motor_current": 43.0, "radial_vibration": 6.0})
        cav = next(d for d in r["diagnoses"] if d["id"] == "FM-CAVITATION")
        self.assertEqual(cav["root_causes"][0]["id"], "RC-RUNOUT")
        self.assertNotIn("CONTRADICTS", {e["outcome"] for e in cav["evidence"]})

    def test_discharge_pressure_band_brackets_curve_over_por(self):
        g, p = default_graph(), _pump_params()
        pt = g.nodes["PT-102"]
        p_s = g.nodes["PT-101"]["normal_value"]
        for q in p["por_flow_m3h"]:
            head = pump_curve_head_m(q, p["shutoff_head_m"], p["rated_flow_m3h"], p["rated_head_m"])
            self.assertTrue(pt["lo"] <= p_s + head * _bar_per_m() <= pt["hi"], q)
        self.assertGreater(p_s + p["shutoff_head_m"] * _bar_per_m(), pt["hi"])  # shut-off reads HIGH at design suction

    def test_thrust_bearing_is_at_the_drive_end(self):
        # Overhung end-suction pump: paired angular-contact (thrust) bearing at the coupling end, radial at the impeller.
        g = default_graph()
        self.assertEqual(g.nodes["P-101.BRG-DE"]["parameters"]["function"], "thrust")
        self.assertIn("7310", g.nodes["P-101.BRG-DE"]["parameters"]["type"])
        self.assertEqual(g.nodes["P-101.BRG-NDE"]["parameters"]["function"], "radial")


class TestValidationGaps(unittest.TestCase):
    def setUp(self):
        self.g = build_graph()

    def _problems(self, g) -> str:
        return "\n".join(validate_graph(g))

    def test_duplicate_signal_key(self):
        self.g.nodes["VT-102"]["key"] = "radial_vibration"
        self.assertIn("used by more than one signal", self._problems(self.g))

    def test_alarm_limits_must_increase(self):
        self.g.nodes["FT-101"]["lo"] = 130.0  # above hi = 120
        self.assertIn("alarm limits must increase", self._problems(self.g))

    def test_unreachable_symptom_state(self):
        sid = symptom_id("npsh_margin", State.HIGH)  # NPSH-101 has no hi / hi_hi limit
        self.g.add_node(sid, node_type=NodeType.SYMPTOM.value, key="npsh_margin", state="HIGH", name="x")
        self.g.add_edge(sid, "NPSH-101", relation=Relation.OBSERVED_BY.value)
        self.assertIn("can never be observed", self._problems(self.g))

    def test_symptom_key_must_match_signal(self):
        self.g.nodes[symptom_id("flow", State.LOW)]["key"] = "flow_typo"
        self.assertIn("differs from its signal's key", self._problems(self.g))

    def test_root_cause_without_failure_mode_and_bad_prior(self):
        self.g.remove_edge("RC-DENSE-FLUID", "FM-OVERLOAD")
        self.g.nodes["RC-SOFT-FOOT"]["prior"] = 1.5
        problems = self._problems(self.g)
        self.assertIn("RC-DENSE-FLUID causes no failure mode", problems)
        self.assertIn("RC-SOFT-FOOT: prior", problems)

    def test_signature_edge_attributes(self):
        self.g.edges["FM-CAVITATION", symptom_id("npsh_margin", State.LOW)]["weight"] = 0
        del self.g.edges["FM-SEAL-LEAK", symptom_id("seal_leak", State.HIGH)]["key_symptom"]
        problems = self._problems(self.g)
        self.assertIn("must be a positive number", problems)
        self.assertIn("key_symptom must be true or false", problems)

    def test_failure_mode_needs_one_location(self):
        self.g.remove_edge("FM-SEAL-LEAK", "P-101.SEAL")
        self.assertIn("FM-SEAL-LEAK must occur in exactly one", self._problems(self.g))

    def test_dangling_reference_raises_value_error(self):
        bad_sensor = dataclasses.replace(PUMP_KB.sensors[0], monitors="P-101.NOPE")
        kb = dataclasses.replace(PUMP_KB, sensors=(bad_sensor,) + PUMP_KB.sensors[1:])
        with self.assertRaisesRegex(ValueError, "unknown node 'P-101.NOPE'"):
            build_graph(kb)

    def test_turtle_literal_special_floats(self):
        self.assertEqual(_literal(float("nan")), '"NaN"^^xsd:double')
        self.assertEqual(_literal(float("inf")), '"INF"^^xsd:double')
        self.assertEqual(_literal(float("-inf")), '"-INF"^^xsd:double')


class TestLLMRetrieval(unittest.TestCase):
    def setUp(self):
        self.result = diagnose_fault(_scenario("cavitation_clogged_strainer").sensor_states)
        self.sub = retrieve_subgraph(self.result)

    def test_root_cause_evidence_is_linked_to_its_sensor(self):
        # The strainer DP evidence used to be retrieved without the sensor that observes it.
        self.assertEqual(out_neighbors(self.sub, symptom_id("strainer_dp", State.HIGH), Relation.OBSERVED_BY), ["PDT-100"])

    def test_active_alarms_are_retrieved_with_their_signal(self):
        for alarm in self.result["active_alarms"]:
            self.assertIn(alarm["id"], self.sub)
            self.assertEqual(len(in_neighbors(self.sub, alarm["id"], Relation.TRIGGERS)), 1)

    def test_prompt_grounds_root_causes_and_lower_confidence_alternatives(self):
        ctx = build_llm_context(self.result)
        self.assertIn("Debris on the strainer adds suction-side pressure loss", ctx)
        self.assertIn("evidence [PDT-100] strainer_dp: expected HIGH, observed HIGH -> MATCH", ctx)
        discrete = build_llm_context(diagnose_fault(_scenario("discrete_states_input").sensor_states))
        self.assertIn("## Hypotheses below the reporting threshold", discrete)
        self.assertIn("[FM-IMBALANCE]", discrete)

    def test_formulas_only_for_computed_virtual_sensors(self):
        runout = 1.2 * runout_flow_m3h(60, 100, 50)
        ctx = build_llm_context(diagnose_fault({"flow": runout, "suction_pressure": 1.5, "discharge_pressure": 2.0,
                                                "motor_current": 20}))
        self.assertIn("[NPSH-101] formula", ctx)
        self.assertNotIn("[HEAD-101] formula", ctx)

    def test_healthy_prompt_says_no_diagnosis(self):
        ctx = build_llm_context(diagnose_fault(BASELINE))
        self.assertIn("## Diagnoses (ranked)\n- none", ctx)


class TestCLIAndDocs(unittest.TestCase):
    def _exit_code(self, argv: list[str]) -> int:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
            cli.main(argv)
        return cm.exception.code

    def test_bad_readings_are_usage_errors(self):
        self.assertEqual(self._exit_code(["--readings", "{bad json"]), 2)
        self.assertEqual(self._exit_code(["--readings", "[1, 2]"]), 2)

    def test_output_flags_need_an_input(self):
        self.assertEqual(self._exit_code(["--json"]), 2)
        self.assertEqual(self._exit_code(["--scenario", "seal_leak", "--json", "--llm"]), 2)

    def test_readings_flag_runs(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cli.main(["--readings", '{"flow": 2, "discharge_pressure": 1.1, "motor_current": 13}']), 0)
        self.assertIn("Dry running", out.getvalue())

    def test_scenario_json_output_is_valid_json(self):
        # The "Scenario: ..." header used to be printed before the JSON, so `--json` output could not be parsed.
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cli.main(["--scenario", "seal_leak", "--json"])
        self.assertEqual(json.loads(out.getvalue())["status"], "FAULT_DETECTED")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            cli.main(["--scenario", "seal_leak", "--llm"])
        self.assertTrue(out.getvalue().startswith("# SYSTEM"))

    def test_scenario_check_includes_secondary_failure_modes(self):
        s = _scenario("misalignment_with_bearing_distress")
        result = diagnose_fault(s.sensor_states)
        self.assertTrue(cli.scenario_passes(s, result))
        self.assertFalse(cli.scenario_passes(dataclasses.replace(s, expected_secondary=()), result))

    def test_reference_doc_lists_actions_and_design_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = write_reference(default_graph(), Path(tmp) / "kb.md").read_text(encoding="utf-8")
        row = next(line for line in text.splitlines() if line.startswith("| RC-STRAINER-CLOGGED "))
        self.assertTrue(row.rstrip().endswith("| A-CLEAN-STRAINER |"))
        self.assertIn("- **Immediate response:** A-LIMIT-FLOW, A-NPSH-CHECK", text)
        self.assertIn("7310 BECBM pair", text)


class TestIncompleteAndImpossibleReadings(unittest.TestCase):
    """Cases in which the engine used to name a fault, or report HEALTHY, without enough evidence."""

    def test_one_normal_reading_is_not_healthy(self):
        r = diagnose_fault({"fluid_temperature": 30})
        self.assertEqual(r["status"], "INSUFFICIENT_DATA")
        self.assertTrue(any("could not be ruled out" in w for w in r["warnings"]))

    def test_one_high_vibration_is_only_a_suspicion(self):
        r = diagnose_fault({"radial_vibration": 6.0})
        self.assertEqual(r["status"], "FAULT_SUSPECTED")
        for d in r["diagnoses"]:
            self.assertNotIn("CORRECTIVE", [a["type"] for a in d["recommended_actions"]])

    def test_stopped_pump_without_current_reading(self):
        stopped = {**BASELINE, "flow": 0, "discharge_pressure": 1.6}
        without = {k: v for k, v in stopped.items() if k != "motor_current"}
        r = diagnose_fault(without)
        self.assertEqual((r["status"], r["diagnoses"]), ("INSUFFICIENT_DATA", []))
        self.assertEqual(diagnose_fault({**stopped, "motor_current": "OFF"})["status"], "NOT_RUNNING")
        self.assertNotIn("motor_current", diagnose_fault({**BASELINE, "motor_current": "ON"})["observations"])

    def test_deadheading_found_when_current_is_just_normal(self):
        readings = {**BASELINE, "flow": 0, "suction_pressure": 1.0, "discharge_pressure": 6.86,
                    "seal_chamber_temperature": 60}
        for amps in (21, 23):
            r = diagnose_fault({**readings, "motor_current": amps})
            self.assertEqual(r["diagnoses"][0]["id"], "FM-DEADHEAD", amps)

    def test_impossible_readings_are_ignored_with_a_warning(self):
        for key, value in (("suction_pressure", -0.4), ("suction_pressure", 160), ("discharge_pressure", 650),
                           ("fluid_temperature", -233.426), ("fluid_temperature", -68.12963),
                           ("fluid_temperature", 303), ("motor_current", -5)):
            r = diagnose_fault({**BASELINE, key: value})
            self.assertNotIn(key, r["observations"], (key, value))
            self.assertTrue(any("outside the valid range" in w for w in r["warnings"]), (key, value))
            self.assertEqual(r["diagnoses"], [], (key, value))

    def test_normal_readings_alone_never_point_to_a_fault(self):
        for missing in BASELINE:
            r = diagnose_fault({k: v for k, v in BASELINE.items() if k != missing})
            self.assertEqual(r["diagnoses"], [], missing)
            self.assertIn(r["status"], ("HEALTHY", "INSUFFICIENT_DATA"), missing)

    def test_key_and_tag_given_together(self):
        r = diagnose_fault({**BASELINE, "FT-101": 2})
        self.assertEqual(r["observations"]["flow"]["value"], 100.0)
        self.assertTrue(any("more than once" in w for w in r["warnings"]))

    def test_contradicted_suction_valve_gets_no_action(self):
        r = diagnose_fault(next(s for s in SCENARIOS if s.name == "cavitation_clogged_strainer").sensor_states)
        d = r["diagnoses"][0]
        valve = next(c for c in d["root_causes"] if c["id"] == "RC-SUCTION-VALVE-THROTTLED")
        self.assertEqual(valve["status"], "RULED_OUT")
        self.assertNotIn("A-OPEN-SUCTION-VALVE", [a["id"] for a in d["recommended_actions"]])

    def test_cavitation_head_loss_agrees_with_npsh3(self):
        """NPSH3 is defined at 3 % head loss, so a larger loss needs NPSHa below NPSH3."""
        for s in SCENARIOS:
            q = diagnose_fault(s.sensor_states)["derived_quantities"]
            if s.expected_primary == "FM-CAVITATION" and "head_ratio" in q:
                self.assertLess(q["head_ratio"], 0.97)
                self.assertLess(q["npsh_margin"], 1.0, s.name)


if __name__ == "__main__":
    unittest.main()
