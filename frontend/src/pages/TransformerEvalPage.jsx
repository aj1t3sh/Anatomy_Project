import React, { useEffect, useState } from "react";
import { BarChart3, Loader2 } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function TransformerEvalPage() {
  const { showToast } = useToast();
  const [history, setHistory] = useState(null);
  const [evaluation, setEvaluation] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([api.get("/module2/training/history"), api.get("/module2/evaluation")])
      .then(([h, ev]) => {
        setHistory(h.data);
        setEvaluation(ev.data);
      })
      .catch((err) => showToast(extractErrorMessage(err), "error"))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="py-20 flex justify-center gap-2 text-slate-500">
        <Loader2 className="w-5 h-5 animate-spin text-teal-600" /> Loading real training logs...
      </div>
    );
  }

  const buildCurve = (key) => {
    const h = history?.[key];
    if (!h) return [];
    return (h.train_loss || []).map((tl, idx) => ({
      epoch: idx + 1,
      train_loss: tl,
      val_loss: h.val_loss?.[idx],
    }));
  };

  const enc = evaluation?.models?.encoder;
  const dec = evaluation?.models?.decoder;
  const s2s = evaluation?.models?.encoder_decoder;
  const cm = enc?.test_metrics?.body_system?.confusion_matrix || [];
  const labels = enc?.test_metrics?.body_system?.labels || [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-navy-800 flex items-center gap-2">
          <BarChart3 className="w-6 h-6 text-teal-600" /> Transformer Training & Evaluation Dashboard
        </h1>
        <p className="text-sm text-slate-500">{evaluation?.configuration_justification}</p>
      </div>

      {/* Model Comparison Summary */}
      <div className="card overflow-hidden">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 border-b text-xs uppercase text-slate-500">
            <tr>
              <th className="text-left px-4 py-3">Model</th>
              <th className="text-right px-4 py-3">Params</th>
              <th className="text-right px-4 py-3">Best Val Loss</th>
              <th className="text-right px-4 py-3">Duration</th>
              <th className="text-left px-4 py-3">Key Test Metric</th>
            </tr>
          </thead>
          <tbody className="divide-y">
            {enc && (
              <tr>
                <td className="px-4 py-3 font-semibold text-navy-800">Encoder-Only Classifier</td>
                <td className="px-4 py-3 text-right">{enc.parameters?.toLocaleString()}</td>
                <td className="px-4 py-3 text-right">{enc.best_val_loss}</td>
                <td className="px-4 py-3 text-right">{enc.training_duration_seconds}s</td>
                <td className="px-4 py-3 text-teal-700 font-semibold">
                  Sys Acc: {(enc.test_metrics.body_system.accuracy * 100).toFixed(1)}% · Diff Acc: {(enc.test_metrics.difficulty.accuracy * 100).toFixed(1)}%
                </td>
              </tr>
            )}
            {dec && (
              <tr>
                <td className="px-4 py-3 font-semibold text-navy-800">Decoder-Only Causal LM</td>
                <td className="px-4 py-3 text-right">{dec.parameters?.toLocaleString()}</td>
                <td className="px-4 py-3 text-right">{dec.best_val_loss}</td>
                <td className="px-4 py-3 text-right">{dec.training_duration_seconds}s</td>
                <td className="px-4 py-3 text-teal-700 font-semibold">
                  Test PPL: {dec.test_metrics.test_perplexity} · F1: {dec.test_metrics.avg_token_f1}
                </td>
              </tr>
            )}
            {s2s && (
              <tr>
                <td className="px-4 py-3 font-semibold text-navy-800">Encoder-Decoder Seq2Seq</td>
                <td className="px-4 py-3 text-right">{s2s.parameters?.toLocaleString()}</td>
                <td className="px-4 py-3 text-right">{s2s.best_val_loss}</td>
                <td className="px-4 py-3 text-right">{s2s.training_duration_seconds}s</td>
                <td className="px-4 py-3 text-teal-700 font-semibold">
                  Test PPL: {s2s.test_metrics.test_perplexity} · ROUGE-L: {s2s.test_metrics.avg_rouge_l}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Real Loss Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {[
          { key: "encoder", title: "Encoder-Only Loss Curve" },
          { key: "decoder", title: "Decoder-Only Loss Curve" },
          { key: "encoder_decoder", title: "Seq2Seq Loss Curve" },
        ].map((item) => (
          <div key={item.key} className="card p-4">
            <h3 className="text-sm font-bold text-navy-800 mb-3">{item.title}</h3>
            <div className="h-52">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={buildCurve(item.key)}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line type="monotone" dataKey="train_loss" stroke="#0D9488" dot={false} strokeWidth={2} />
                  <Line type="monotone" dataKey="val_loss" stroke="#0B1F3A" dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        ))}
      </div>

      {/* Decoder Sampling Comparison */}
      {dec?.sampling_comparison && (
        <div className="card p-5 space-y-3">
          <h2 className="text-base font-bold text-navy-800">Decoder Sampling Comparison</h2>
          <p className="text-xs text-slate-500">Prompt: "{dec.sampling_comparison_prompt}"</p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {dec.sampling_comparison.map((s, idx) => (
              <div key={idx} className="p-3.5 rounded-lg border bg-slate-50">
                <p className="text-xs font-bold text-teal-700">{s.config}</p>
                <p className="text-sm text-navy-800 mt-1">{s.output}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Confusion Matrix */}
      {cm.length > 0 && (
        <div className="card p-5 overflow-x-auto">
          <h2 className="text-base font-bold text-navy-800 mb-3">Encoder Body-System Confusion Matrix (Test Split)</h2>
          <table className="text-xs border-collapse">
            <thead>
              <tr>
                <th className="p-2 text-left text-slate-500">True \ Pred</th>
                {labels.map((l) => (
                  <th key={l} className="p-2 text-center font-semibold text-navy-800">{l.split(" ")[0]}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {cm.map((row, ri) => (
                <tr key={ri}>
                  <td className="p-2 font-semibold text-navy-800">{labels[ri]?.split(" ")[0]}</td>
                  {row.map((val, ci) => (
                    <td
                      key={ci}
                      className={`p-2 text-center border rounded font-bold ${
                        ri === ci && val > 0 ? "bg-teal-600 text-white" : val > 0 ? "bg-rose-100 text-rose-800" : "bg-slate-50 text-slate-400"
                      }`}
                    >
                      {val}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
