import React, { useState } from "react";
import { AlertTriangle, BookOpen, CheckCircle2, Database, Loader2, Send } from "lucide-react";
import { Link } from "react-router-dom";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function RagQueryPage() {
  const { showToast } = useToast();
  const [question, setQuestion] = useState("What is the function of the mitral valve?");
  const [topK, setTopK] = useState(5);
  const [threshold, setThreshold] = useState(0.35);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const handleAsk = async (e) => {
    e.preventDefault();
    setLoading(true);
    setResult(null);
    try {
      const { data } = await api.post("/module3/query", {
        question,
        top_k: Number(topK),
        similarity_threshold: Number(threshold),
      });
      setResult(data);
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-navy-800 flex items-center gap-2">
            <BookOpen className="w-6 h-6 text-teal-600" /> Module 3 · Anatomy RAG Q&A
          </h1>
          <p className="text-sm text-slate-500">
            Grounded answers backed by ChromaDB textbook passages with mandatory citations and refusal.
          </p>
        </div>
        <Link to="/module3/knowledge-base" className="btn-outline text-xs py-2">
          <Database className="w-4 h-4" /> Manage Knowledge Base
        </Link>
      </div>

      <form onSubmit={handleAsk} className="card p-6 space-y-4">
        <div>
          <label className="label-text">Anatomy Question</label>
          <textarea
            rows={2}
            required
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            className="input-field"
            placeholder="Ask a textbook-grounded anatomy question (or test an out-of-scope question for refusal)..."
          />
        </div>
        <div className="flex flex-wrap items-end gap-4">
          <div>
            <label className="label-text">Top-k Chunks</label>
            <input type="number" min="1" max="15" value={topK} onChange={(e) => setTopK(e.target.value)} className="input-field w-28" />
          </div>
          <div>
            <label className="label-text">Min Similarity ({threshold})</label>
            <input type="range" min="0.1" max="0.8" step="0.05" value={threshold} onChange={(e) => setThreshold(e.target.value)} className="w-40 accent-teal-600" />
          </div>
          <button type="submit" disabled={loading} className="btn-primary">
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
            Retrieve & Answer
          </button>
        </div>
      </form>

      {result && (
        <div className="space-y-4">
          <div className={`card p-6 border ${result.refused ? "bg-amber-50 border-amber-300" : "bg-white border-teal-200"}`}>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <div className="flex items-center gap-2">
                {result.refused ? (
                  <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-bold bg-amber-200 text-amber-900">
                    <AlertTriangle className="w-3.5 h-3.5" /> Refused (Insufficient Evidence)
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800">
                    <CheckCircle2 className="w-3.5 h-3.5" /> Grounded in Textbook
                  </span>
                )}
              </div>
              <span className="text-xs font-semibold text-navy-800">
                Evidence Confidence: {(result.confidence * 100).toFixed(1)}%
              </span>
            </div>
            <p className="text-sm text-navy-800 leading-relaxed">{result.answer}</p>
            {result.general_note && (
              <p className="text-xs text-slate-500 mt-3 italic">{result.general_note}</p>
            )}
          </div>

          {(result.sources || []).length > 0 && (
            <div className="card p-5">
              <h2 className="text-sm font-bold uppercase tracking-wider text-navy-700 mb-3">Sources & Citations</h2>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {result.sources.map((src, i) => (
                  <div key={i} className="p-3 rounded-lg bg-slate-50 border text-xs space-y-1">
                    <p className="font-bold text-navy-800">{src.document}</p>
                    <p className="text-slate-600">
                      Section: <span className="font-medium">{src.section}</span>
                      {src.page !== null && src.page !== undefined ? ` · Page ${src.page}` : ""}
                    </p>
                    <p className="text-slate-500">Chunk ID: {src.chunk_id} · Similarity: {src.similarity}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {(result.retrieved_chunks || []).length > 0 && (
            <div className="card p-5">
              <h2 className="text-sm font-bold uppercase tracking-wider text-navy-700 mb-3">
                Retrieved Chunks ({result.retrieved_chunks.length})
              </h2>
              <div className="space-y-2.5">
                {result.retrieved_chunks.map((ch, i) => (
                  <div key={i} className="p-3 rounded-lg border bg-white text-xs">
                    <div className="flex justify-between font-semibold text-teal-700 mb-1">
                      <span>{ch.chunk_id}</span>
                      <span>sim: {ch.similarity}</span>
                    </div>
                    <p className="text-slate-700 leading-relaxed">{ch.content}</p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
