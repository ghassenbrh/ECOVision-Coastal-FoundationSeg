"""
GREENATHON 1.0 - Challenge 3: Coastal-FoundationSeg
Team: ECOVision 4.0
Section 7 Final Deliverable Packager -> submissions/ECOVision_4.0_Final_Deliverables.zip

Organizes every mandatory item from Section 7 ("Format de soumission", page 5) cleanly
at the root and in structured folders so the jury can verify every rubric item in seconds:
  1. Modèle (.pt et .onnx + NCNN FP16): models/
  2. Code complet reproductible: src/, app/, raspberry_pi_deploy/, notebooks/, scripts/, workflows/
  3. Fichier des paramètres et des versions: parametres_et_versions.json + requirements.txt
  4. Rapport PDF de 10 pages maximum: ECOVision_4.0_Rapport_Scientifique.pdf (6 pages)
  5. Schéma du workflow des agents IA: schema_workflow_agents_IA.png + workflows/
  6. Résultats des 3 à 5 entraînements (seeds) sur le jeu de test: resultats_3_seeds_test/
  7. Courbe précision-latence-énergie: courbe_precision_latence_energie.png
"""

import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def build_submission_bundle():
    out_zip = ROOT / "submissions" / "ECOVision_4.0_Final_Deliverables.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    # Top-level spotlight mappings matching exact Section 7 wording
    spotlight_files = [
        (ROOT / "README.md", "README.md"),
        (ROOT / "requirements.txt", "requirements.txt"),
        (ROOT / "configs" / "reproducibility_params_and_versions.json", "parametres_et_versions.json"),
        (ROOT / "report" / "ECOVision_4.0_Rapport_Scientifique.pdf", "ECOVision_4.0_Rapport_Scientifique.pdf"),
        (ROOT / "outputs" / "p6_automl_agent" / "p6_agent_workflow_diagram.png", "schema_workflow_agents_IA.png"),
        (ROOT / "outputs" / "p6_automl_agent" / "p6_pareto_precision_latency_energy.png", "courbe_precision_latence_energie.png"),
        (ROOT / "results_multiseeds_test" / "ECOVision_4.0_3Seeds_Test_Results.csv", "resultats_3_seeds_test/ECOVision_4.0_3Seeds_Test_Results.csv"),
        (ROOT / "results_multiseeds_test" / "ECOVision_4.0_3Seeds_Test_Results.json", "resultats_3_seeds_test/ECOVision_4.0_3Seeds_Test_Results.json"),
        # Mandatory .pt and .onnx Student models (+ FP16, INT8, NCNN)
        (ROOT / "raspberry_pi_deploy" / "models" / "ecovision_student_fp32.pt", "models/ecovision_student_fp32.pt"),
        (ROOT / "raspberry_pi_deploy" / "models" / "ecovision_student_fp32.onnx", "models/ecovision_student_fp32.onnx"),
        (ROOT / "raspberry_pi_deploy" / "models" / "ecovision_student_fp16.onnx", "models/ecovision_student_fp16.onnx"),
        (ROOT / "raspberry_pi_deploy" / "models" / "ecovision_student_int8.onnx", "models/ecovision_student_int8.onnx"),
        (ROOT / "raspberry_pi_deploy" / "models" / "p5_edge_export_audit.json", "models/p5_edge_export_audit.json"),
    ]

    # Include NCNN ARM64 package inside models/ecovision_ncnn_model/
    ncnn_dir = ROOT / "raspberry_pi_deploy" / "models" / "ecovision_ncnn_model"
    if ncnn_dir.exists():
        for fp in ncnn_dir.iterdir():
            if fp.is_file():
                spotlight_files.append((fp, f"models/ecovision_ncnn_model/{fp.name}"))

    code_and_doc_dirs = [
        "src",
        "app",
        "configs",
        "workflows",
        "notebooks",
        "scripts",
        "report",
        "outputs/p1_data_audit",
        "outputs/p6_automl_agent",
    ]
    # Also include Raspberry Pi benchmark scripts without duplicating model binaries twice
    rpi_scripts = [
        ROOT / "raspberry_pi_deploy" / "rpi_jury_benchmark.py",
        ROOT / "raspberry_pi_deploy" / "setup_raspberry_pi.sh",
        ROOT / "raspberry_pi_deploy" / "p5_jury_live_results.json",
    ]

    added_arcnames = set()
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for src_p, arc_name in spotlight_files:
            if src_p.exists() and arc_name not in added_arcnames:
                zf.write(src_p, arc_name)
                added_arcnames.add(arc_name)

        for rp in rpi_scripts:
            if rp.exists():
                arc = rp.relative_to(ROOT).as_posix()
                if arc not in added_arcnames:
                    zf.write(rp, arc)
                    added_arcnames.add(arc)

        for rel_d in code_and_doc_dirs:
            d = ROOT / rel_d
            if not d.exists():
                continue
            for fp in sorted(d.rglob("*")):
                if not fp.is_file():
                    continue
                if "__pycache__" in fp.parts or fp.name.startswith("_tmp") or fp.name.startswith("_smoke"):
                    continue
                arc = fp.relative_to(ROOT).as_posix()
                if arc not in added_arcnames:
                    zf.write(fp, arc)
                    added_arcnames.add(arc)

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[Deliverables] Cleanly packaged {len(added_arcnames)} files -> {out_zip} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    build_submission_bundle()
