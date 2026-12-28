import React, { useState } from "react";
import { CheckCircle2, Image as ImageIcon, Loader2, Upload, XCircle } from "lucide-react";
import api, { extractErrorMessage } from "../services/api";
import { useToast } from "../context/ToastContext";

export default function DiagramEvalPage() {
  const { showToast } = useToast();
  const [topic, setTopic] = useState("Human Heart Anterior View");
  const [expectedLabels, setExpectedLabels] = useState("Aorta, Superior vena cava, Pulmonary artery, Right atrium, Left ventricle");
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const handleFileChange = (e) => {
    const f = e.target.files?.[0] || null;
    setFile(f);
    setPreview(f ? URL.createObjectURL(f) : null);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) {
      showToast("Upload a labelled anatomy diagram first.", "error");
      return;
    }
    setLoading(true);
    setResult(null);
    const fd = new FormData();
    fd.append("file", file);
    fd.append("topic", topic);
    fd.append("expected_labels", expectedLabels);
    try {
      const { data } = await api.post("/module1/image", fd);
      setResult(data);
      showToast(`Diagram evaluated: ${data.overall_score}%`, "success");
    } catch (err) {
      showToast(extractErrorMessage(err), "error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-navy-800 flex items-center gap-2">
          <ImageIcon className="w-6 h-6 text-teal-600" /> Labelled Diagram Evaluation
        </h1>
        <p className="text-sm text-slate-500">
          Upload a labelled anatomy diagram for Gemini Vision verification against expected structures.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <form onSubmit={handleSubmit} className="card p-6 space-y-4">
          <div>
            <label className="label-text">Diagram Topic</label>
            <input value={topic} onChange={(e) => setTopic(e.target.value)} className="input-field" />
          </div>
          <div>
            <label className="label-text">Expected Anatomical Labels (comma-separated)</label>
            <textarea
              rows={2}
              value={expectedLabels}
              onChange={(e) => setExpectedLabels(e.target.value)}
              className="input-field"
            />
          </div>
          <label className="btn-outline cursor-pointer w-full">
            <Upload className="w-4 h-4" /> Select Diagram (.png, .jpg, .webp)
            <input type="file" accept="image/*" className="hidden" onChange={handleFileChange} />
          </label>
          {file && <p className="text-xs text-teal-700 font-medium">Selected: {file.name}</p>}
          <button type="submit" disabled={loading || !file} className="btn-primary w-full">
            {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <ImageIcon className="w-4 h-4" />}
            Evaluate Diagram Labels
          </button>
        </form>

        <div className="card p-4 flex items-center justify-center bg-slate-50 min-h-[260px]">
          {preview ? (
            <img src={preview} alt="Uploaded anatomy diagram" className="max-h-72 rounded-lg object-contain" />
          ) : (
            <p className="text-sm text-slate-400">Diagram preview will appear here</p>
          )}
        </div>
      </div>

      {result && (
        <div className="space-y-4">
          <div className="card p-5 flex items-center justify-between bg-navy-800 text-white">
            <div>
              <h2 className="text-sm uppercase tracking-wider text-teal-100">Overall Diagram Score</h2>
              <p className="text-xs text-slate-300 mt-1">
                {result.labels?.length || 0} visible label(s) evaluated
              </p>
            </div>
            <span className="text-4xl font-bold">{result.overall_score}%</span>
          </div>

          <div className="card overflow-hidden">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 border-b text-xs uppercase text-slate-500">
                <tr>
                  <th className="text-left px-4 py-3">Detected Label</th>
                  <th className="text-left px-4 py-3">Expected</th>
                  <th className="text-left px-4 py-3">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y">
                {(result.labels || []).map((lbl, idx) => (
                  <tr key={idx}>
                    <td className="px-4 py-3 font-medium text-navy-800">{lbl.text}</td>
                    <td className="px-4 py-3 text-slate-600">{lbl.expected}</td>
                    <td className="px-4 py-3">
                      {lbl.correct ? (
                        <span className="inline-flex items-center gap-1 text-emerald-700 font-semibold text-xs">
                          <CheckCircle2 className="w-4 h-4" /> Correct
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-rose-700 font-semibold text-xs">
                          <XCircle className="w-4 h-4" /> Incorrect
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
