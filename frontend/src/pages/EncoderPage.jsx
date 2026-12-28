import React, { useState } from "react";
import { Activity, Loader2 } from "lucide-react";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function EncoderPage() {
  const { showToast } = useToast();
  const [question, setQuestion] = useState("Explain the function of the mitral valve.");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const handlePredict = async (e) => {
    e.preventDefault();
    setLoading(true);
    try {
      const { data } = await api.post("/module2/encoder/predict", { question });
      setResult(data);
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-navy-800 flex items-center gap-2">
          <Activity className="w-6 h-6 text-teal-600" /> Encoder-Only Question Classifier
        </h1>
        <p className="text-sm text-slate-500">
          Custom PyTorch Encoder-Only Transformer predicting anatomical body system and viva difficulty.
        </p>
      </div>

      <form onSubmit={handlePredict} className="card p-6 space-y-4">
        <label className="label-text">Anatomy Question</label>
        <textarea
          rows={3}
          required
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          className="input-field"
        />
        <button type="submit" disabled={loading} className="btn-primary">
          {loading && <Loader2 className="w-4 h-4 animate-spin" />} Classify Question
        </button>
      </form>

      {result && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div className="card p-5 border-teal-200 bg-teal-50/60">
            <p className="text-xs font-semibold uppercase text-teal-800">Predicted Body System</p>
            <p className="text-xl font-bold text-navy-800 mt-1">{result.body_system}</p>
            <p className="text-xs text-slate-600 mt-2">
              Confidence: {(result.body_system_confidence * 100).toFixed(1)}%
            </p>
          </div>
          <div className="card p-5 border-navy-100 bg-navy-50/60">
            <p className="text-xs font-semibold uppercase text-navy-700">Predicted Difficulty</p>
            <p className="text-xl font-bold text-navy-800 mt-1">{result.difficulty}</p>
            <p className="text-xs text-slate-600 mt-2">
              Confidence: {(result.difficulty_confidence * 100).toFixed(1)}%
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
