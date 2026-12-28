import React, { useEffect, useState } from "react";
import { BarChart3, Database, Loader2, Trash2, Upload } from "lucide-react";
import api, { extractErrorMessage } from "../services/api";
import { useAuth } from "../context/AuthContext";
import { useToast } from "../context/ToastContext";

export default function KnowledgeBasePage() {
  const { user } = useAuth();
  const { showToast } = useToast();
  const [docs, setDocs] = useState([]);
  const [chromaCount, setChromaCount] = useState(0);
  const [evalReport, setEvalReport] = useState(null);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [evaluating, setEvaluating] = useState(false);

  const [form, setForm] = useState({
    document: "",
    source: "Open Educational Reference",
    license_info: "CC BY 4.0",
    chunk_size: 600,
    chunk_overlap: 100,
  });
  const [file, setFile] = useState(null);

  const canManage = user?.role === "admin" || user?.role === "professor";

  const loadDocs = async () => {
    setLoading(true);
    try {
      const { data } = await api.get("/module3/documents");
      setDocs(data.documents || []);
      setChromaCount(data.total_chunks_in_chroma || 0);
      const evRes = await api.get("/module3/evaluation/latest").catch(() => null);
      if (evRes?.data) setEvalReport(evRes.data);
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDocs();
  }, []);

  const handleIngest = async (e) => {
    e.preventDefault();
    if (!file) return showToast("Select a document to upload.", "error");
    setUploading(true);
    const fd = new FormData();
    fd.append("file", file);
    Object.entries(form).forEach(([k, v]) => fd.append(k, String(v)));
    try {
      const { data } = await api.post("/module3/ingest", fd);
      showToast(`Indexed ${data.chunks_indexed} chunks into ChromaDB.`, "success");
      setFile(null);
      setForm({ ...form, document: "" });
      loadDocs();
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId) => {
    try {
      await api.delete(`/module3/documents/${docId}`);
      showToast("Document and embeddings removed.", "success");
      loadDocs();
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    }
  };

  const handleEvaluate = async () => {
    setEvaluating(true);
    try {
      const { data } = await api.post("/module3/evaluate", { top_k: 5, similarity_threshold: 0.35 });
      setEvalReport(data);
      showToast("24-question RAG evaluation complete.", "success");
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    } finally {
      setEvaluating(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-navy-800 flex items-center gap-2">
            <Database className="w-6 h-6 text-teal-600" /> Knowledge-Base Management
          </h1>
          <p className="text-sm text-slate-500">
            {docs.length} tracked document(s) · {chromaCount} vector chunk(s) persisted in ChromaDB.
          </p>
        </div>
        <button onClick={handleEvaluate} disabled={evaluating} className="btn-navy text-xs py-2">
          {evaluating ? <Loader2 className="w-4 h-4 animate-spin" /> : <BarChart3 className="w-4 h-4" />}
          Run 24-Question RAG Eval
        </button>
      </div>

      {evalReport?.metrics && (
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
          {Object.entries(evalReport.metrics).map(([key, val]) => (
            <div key={key} className="card p-4 text-center">
              <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500">{key.replace(/_/g, " ")}</p>
              <p className="text-xl font-bold text-teal-700 mt-1">{(val * 100).toFixed(1)}%</p>
            </div>
          ))}
        </div>
      )}

      {canManage && (
        <form onSubmit={handleIngest} className="card p-6 space-y-4">
          <h2 className="text-base font-bold text-navy-800">Ingest Anatomy Reference Document</h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <input required placeholder="Document Title" value={form.document} onChange={(e) => setForm({ ...form, document: e.target.value })} className="input-field" />
            <input placeholder="Source" value={form.source} onChange={(e) => setForm({ ...form, source: e.target.value })} className="input-field" />
            <input placeholder="License" value={form.license_info} onChange={(e) => setForm({ ...form, license_info: e.target.value })} className="input-field" />
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label className="btn-outline cursor-pointer">
              <Upload className="w-4 h-4" /> Select File (.pdf, .txt, .md, .csv, .json, .html)
              <input type="file" accept=".pdf,.txt,.md,.csv,.json,.html,.htm" className="hidden" onChange={(e) => setFile(e.target.files?.[0] || null)} />
            </label>
            {file && <span className="text-xs text-teal-700 font-medium">{file.name}</span>}
            <button type="submit" disabled={uploading || !file} className="btn-primary ml-auto">
              {uploading && <Loader2 className="w-4 h-4 animate-spin" />} Ingest & Embed
            </button>
          </div>
        </form>
      )}

      <div className="card overflow-hidden">
        {loading ? (
          <div className="py-12 flex justify-center gap-2 text-slate-500">
            <Loader2 className="w-5 h-5 animate-spin text-teal-600" /> Loading knowledge base...
          </div>
        ) : (
          <table className="w-full text-sm">
            <thead className="bg-slate-50 border-b text-xs uppercase text-slate-500">
              <tr>
                <th className="text-left px-4 py-3">Document</th>
                <th className="text-left px-4 py-3">Source & License</th>
                <th className="text-right px-4 py-3">Chunks</th>
                {canManage && <th className="text-right px-4 py-3">Action</th>}
              </tr>
            </thead>
            <tbody className="divide-y">
              {docs.length === 0 ? (
                <tr><td colSpan={4} className="py-10 text-center text-slate-500">No uploaded documents tracked yet (seed corpus may still be indexed in ChromaDB).</td></tr>
              ) : (
                docs.map((d) => (
                  <tr key={d.document_id}>
                    <td className="px-4 py-3 font-medium text-navy-800">{d.document}</td>
                    <td className="px-4 py-3 text-xs text-slate-600">{d.source} · {d.license}</td>
                    <td className="px-4 py-3 text-right font-semibold text-teal-700">{d.chunks_indexed}</td>
                    {canManage && (
                      <td className="px-4 py-3 text-right">
                        <button onClick={() => handleDelete(d.document_id)} className="p-1.5 text-rose-600 hover:bg-rose-50 rounded-lg">
                          <Trash2 className="w-4 h-4" />
                        </button>
                      </td>
                    )}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
