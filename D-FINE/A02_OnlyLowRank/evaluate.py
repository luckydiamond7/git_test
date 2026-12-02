"""Use the common ablation metrics and timing protocol with model key a02."""
from D_FINE_N_UIE_Ours_N_5_A03_NoLowRank import evaluate_models

if __name__ == "__main__":
    evaluate_models.MODELS["a02"] = __package__
    evaluate_models.main()
