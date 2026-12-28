import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Activity, BarChart3, BrainCircuit, FileText, Loader2, Sparkles } from "lucide-react";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function TransformerLabPage() {
  const { showToast } = useToast();
  const [models, setModels] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .get("/module2/models")
      .then((res) => setModels(res.data.models || []))
      .catch((err) => showToast(extractErrorMessage(err), "error"))
      .finally(() => setLoading(false));
  }, []);

  const routeMap = {
    encoder: "/module2/encoder",
    decoder: "/module2/decoder",
    encoder_decoder: "/module2/encoder-decoder",
  };
  const iconMap = {
    encoder: Activity,
    decoder: Sparkles,
    encoder_decoder: FileText,
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-navy-800 flex items-center gap-2">
            <BrainCircuit className="w-6 h-6 text-teal-600" /> Module 2 · Transformer Laboratory
          </h1>
          <p className="text-sm text-slate-500">
            Three from-scratch PyTorch transformer architectures trained without pretrained weights.
          </p>
        </div>
        <Link to="/module2/evaluation" className="btn-navy text-xs py-2">
          <BarChart3 className="w-4 h-4" /> Training & Evaluation Report
        </Link>
      </div>

      {loading ? (
        <div className="py-16 flex justify-center gap-2 text-slate-500">
          <Loader2 className="w-5 h-5 animate-spin text-teal-600" /> Loading transformer metadata...
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {models.map((m) => {
            const Icon = iconMap[m.id] || BrainCircuit;
            return (
              <div key={m.id} className="card p-6 flex flex-col justify-between space-y-4">
                <div>
                  <div className="flex items-center justify-between mb-3">
                    <div className="p-2.5 rounded-xl bg-teal-50 text-teal-700">
                      <Icon className="w-5 h-5" />
                    </div>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[11px] font-semibold ${
                        m.trained ? "bg-emerald-50 text-emerald-700" : "bg-amber-50 text-amber-700"
                      }`}
                    >
                      {m.trained ? "Trained" : "Not Trained"}
                    </span>
                  </div>
                  <h2 className="font-bold text-navy-800">{m.name}</h2>
                  <p className="text-xs text-slate-500 mt-1">{m.task}</p>
                  <div className="mt-4 text-xs space-y-1 text-slate-600 border-t pt-3">
                    <p>Parameters: <span className="font-semibold text-navy-800">{m.parameters?.toLocaleString() || "—"}</span></p>
                    <p>Vocab Size: <span className="font-semibold text-navy-800">{m.vocab_size || "—"}</span></p>
                    <p>Train Time: <span className="font-semibold text-navy-800">{m.training_duration_seconds ?? "—"}s ({m.device_trained_on || "—"})</span></p>
                  </div>
                </div>
                <Link to={routeMap[m.id] || "/module2"} className="btn-primary text-xs py-2 w-full">
                  Launch Interactive Tester
                </Link>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
