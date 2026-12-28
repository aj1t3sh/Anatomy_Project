import React, { useState } from "react";
import { Loader2, Sparkles } from "lucide-react";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function DecoderPage() {
  const { showToast } = useToast();
  const [prompt, setPrompt] = useState("The student explained the function of the heart.");
  const [temperature, setTemperature] = useState(0.8);
  const [topK, setTopK] = useState(15);
  const [topP, setTopP] = useState(0.9);
  const [maxNewTokens, setMaxNewTokens] = useState(24);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const handleGenerate = async (e) => {
    e.preventDefault();
    setLoading(true);
    try {
      const { data } = await api.post("/module2/decoder/generate", {
        prompt,
        temperature: Number(temperature),
        top_k: Number(topK),
        top_p: Number(topP),
        max_new_tokens: Number(maxNewTokens),
      });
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
          <Sparkles className="w-6 h-6 text-teal-600" /> Decoder-Only Follow-Up Generator
        </h1>
        <p className="text-sm text-slate-500">
          Autoregressive causal PyTorch Transformer with configurable temperature, top-k, and top-p sampling.
        </p>
      </div>

      <form onSubmit={handleGenerate} className="card p-6 space-y-5">
        <div>
          <label className="label-text">Student Context Prompt</label>
          <textarea
            rows={2}
            required
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="input-field"
          />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div>
            <label className="label-text">Temperature: {temperature}</label>
            <input type="range" min="0" max="1.6" step="0.1" value={temperature} onChange={(e) => setTemperature(e.target.value)} className="w-full accent-teal-600" />
          </div>
          <div>
            <label className="label-text">Top-k: {topK}</label>
            <input type="range" min="1" max="50" step="1" value={topK} onChange={(e) => setTopK(e.target.value)} className="w-full accent-teal-600" />
          </div>
          <div>
            <label className="label-text">Top-p: {topP}</label>
            <input type="range" min="0.1" max="1.0" step="0.05" value={topP} onChange={(e) => setTopP(e.target.value)} className="w-full accent-teal-600" />
          </div>
          <div>
            <label className="label-text">Max Tokens: {maxNewTokens}</label>
            <input type="range" min="8" max="48" step="2" value={maxNewTokens} onChange={(e) => setMaxNewTokens(e.target.value)} className="w-full accent-teal-600" />
          </div>
        </div>

        <button type="submit" disabled={loading} className="btn-primary">
          {loading && <Loader2 className="w-4 h-4 animate-spin" />} Generate Follow-Up Question
        </button>
      </form>

      {result && (
        <div className="card p-6 border-teal-200 bg-teal-50/50 space-y-2">
          <p className="text-xs font-bold uppercase tracking-wider text-teal-800">Generated Clinical Follow-Up</p>
          <p className="text-lg font-medium text-navy-800">{result.generated_question}</p>
          <p className="text-xs text-slate-500 pt-2">
            Sampling: temp={result.sampling_config.temperature}, top_k={result.sampling_config.top_k}, top_p={result.sampling_config.top_p}
          </p>
        </div>
      )}
    </div>
  );
}
