import React, { useState } from "react";
import { Link } from "react-router-dom";
import { Image as ImageIcon, Loader2, Mic, Send, Stethoscope, Video } from "lucide-react";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function Module1TextPage() {
  const { showToast } = useToast();
  const [question, setQuestion] = useState("Explain the structure and function of the human heart.");
  const [organSystem, setOrganSystem] = useState("Cardiovascular System");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setResult(null);
    try {
      const { data } = await api.post("/module1/text", {
        question,
        organ_system: organSystem || null,
      });
      setResult(data);
      showToast("Structured anatomy explanation generated.", "success");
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
            <Stethoscope className="w-6 h-6 text-teal-600" /> Module 1 · Multimodal Anatomy Examiner
          </h1>
          <p className="text-sm text-slate-500">
            Ask structured anatomy questions powered by Google Gemini API.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link to="/module1/audio" className="btn-outline text-xs py-2"><Mic className="w-3.5 h-3.5" /> Audio Viva</Link>
          <Link to="/module1/video" className="btn-outline text-xs py-2"><Video className="w-3.5 h-3.5" /> Video</Link>
          <Link to="/module1/image" className="btn-outline text-xs py-2"><ImageIcon className="w-3.5 h-3.5" /> Diagram</Link>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="card p-6 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="md:col-span-2">
            <label className="label-text">Anatomy Viva Question</label>
            <textarea
              rows={3}
              required
              minLength={5}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              className="input-field"
              placeholder="Ask about any organ, structure, or body system..."
            />
          </div>
          <div>
            <label className="label-text">Organ System (optional)</label>
            <select
              value={organSystem}
              onChange={(e) => setOrganSystem(e.target.value)}
              className="input-field"
            >
              <option value="">Any System</option>
              <option value="Cardiovascular System">Cardiovascular System</option>
              <option value="Respiratory System">Respiratory System</option>
              <option value="Nervous System">Nervous System</option>
              <option value="Musculoskeletal System">Musculoskeletal System</option>
              <option value="Digestive System">Digestive System</option>
              <option value="Renal System">Renal System</option>
            </select>
          </div>
        </div>
        <button type="submit" disabled={loading} className="btn-primary">
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
          Ask Gemini Examiner
        </button>
      </form>

      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="card p-5 lg:col-span-2">
            <h2 className="text-sm font-bold uppercase tracking-wider text-teal-700 mb-2">Explanation</h2>
            <p className="text-sm text-navy-800 leading-relaxed">{result.explanation}</p>
          </div>
          <div className="card p-5">
            <h3 className="text-sm font-bold uppercase tracking-wider text-navy-700 mb-2">Key Functions</h3>
            <ul className="list-disc pl-5 space-y-1.5 text-sm text-slate-700">
              {(result.functions || []).map((f, i) => <li key={i}>{f}</li>)}
            </ul>
          </div>
          <div className="card p-5">
            <h3 className="text-sm font-bold uppercase tracking-wider text-navy-700 mb-2">Anatomical Relations</h3>
            <ul className="list-disc pl-5 space-y-1.5 text-sm text-slate-700">
              {(result.relations || []).map((r, i) => <li key={i}>{r}</li>)}
            </ul>
          </div>
          <div className="card p-5 lg:col-span-2 bg-teal-50/70 border-teal-200">
            <h3 className="text-sm font-bold uppercase tracking-wider text-teal-800 mb-1">Clinical Note</h3>
            <p className="text-sm text-navy-800">{result.clinical_note}</p>
          </div>
        </div>
      )}
    </div>
  );
}
