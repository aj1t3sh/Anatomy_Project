"""Reproducible anatomy educational dataset builder for Module 2 custom transformers.

Generates raw and preprocessed train/validation/test splits for:
1. Encoder-Only classification (body_system + difficulty)
2. Decoder-Only causal generation (clinical-correlation follow-up questions)
3. Encoder-Decoder summarization (anatomy passage -> concise revision note)

All records are deduplicated, terminology-normalized, and split without data leakage.
See datasets/README.md for full provenance, licensing, and expansion guidelines.
"""

import json
from pathlib import Path
import random
import re
from typing import Dict, List, Tuple

SEED = 42

# Core structured anatomical facts compiled from standard Terminologia Anatomica
# and open educational physiology concepts (original phrasing for academic use).
SYSTEM_KNOWLEDGE: Dict[str, List[Dict[str, str]]] = {
    "Cardiovascular System": [
        {
            "structure": "mitral valve",
            "alt": "bicuspid valve",
            "function": "prevents backflow of oxygenated blood from the left ventricle into the left atrium during ventricular systole",
            "relation": "guards the left atrioventricular orifice and is anchored by chordae tendineae to papillary muscles",
            "clinical": "mitral regurgitation produces a holosystolic murmur and left atrial enlargement",
            "followup": "What hemodynamic consequence occurs when the mitral valve fails to close completely during systole?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "tricuspid valve",
            "alt": "right atrioventricular valve",
            "function": "prevents retrograde blood flow from the right ventricle into the right atrium during systole",
            "relation": "has three cusps positioned between the right atrium and right ventricle",
            "clinical": "tricuspid regurgitation commonly develops secondary to right ventricular dilation and pulmonary hypertension",
            "followup": "Which clinical sign appears in the jugular veins during severe tricuspid regurgitation?",
            "difficulty": "Basic",
        },
        {
            "structure": "sinoatrial node",
            "alt": "pacemaker node",
            "function": "initiates spontaneous electrical impulses that set the normal sinus rhythm of the heart",
            "relation": "lies in the upper posterior wall of the right atrium near the superior vena cava opening",
            "clinical": "sinoatrial node dysfunction can result in sick sinus syndrome and symptomatic bradycardia",
            "followup": "What happens to the ventricular heart rate if the sinoatrial node stops firing?",
            "difficulty": "Basic",
        },
        {
            "structure": "atrioventricular node",
            "alt": "av junction node",
            "function": "delays electrical conduction briefly so the atria finish contracting before ventricular systole begins",
            "relation": "occupies the triangle of Koch in the lower interatrial septum near the coronary sinus",
            "clinical": "impaired conduction through this node causes first-, second-, or third-degree heart block",
            "followup": "Why does an abnormal delay at the atrioventricular node prolong the PR interval on an ECG?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "left anterior descending artery",
            "alt": "anterior interventricular artery",
            "function": "supplies oxygenated blood to the anterior left ventricle and anterior two-thirds of the interventricular septum",
            "relation": "descends inside the anterior interventricular sulcus after branching from the left coronary artery",
            "clinical": "occlusion frequently produces anterior wall myocardial infarction and severe left ventricular failure",
            "followup": "Which region of the interventricular septum becomes ischemic after proximal anterior descending artery occlusion?",
            "difficulty": "Advanced",
        },
        {
            "structure": "aortic valve",
            "alt": "left semilunar valve",
            "function": "opens during ventricular systole to allow ejection into the aorta and closes during diastole to prevent backflow",
            "relation": "contains three semilunar cusps with the left and right coronary arteries arising from the aortic sinuses",
            "clinical": "calcific aortic stenosis causes syncope, angina, and dyspnea due to left ventricular outflow obstruction",
            "followup": "Why does severe aortic stenosis lead to concentric hypertrophy of the left ventricular wall?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "coronary sinus",
            "alt": "cardiac venous collector",
            "function": "drains most deoxygenated venous blood from the myocardium directly into the right atrium",
            "relation": "courses horizontally in the posterior atrioventricular groove between the left atrium and ventricle",
            "clinical": "it serves as an anatomical route for left ventricular pacing lead placement in resynchronization therapy",
            "followup": "Which cardiac chamber directly receives venous drainage from the coronary sinus?",
            "difficulty": "Advanced",
        },
        {
            "structure": "interventricular septum",
            "alt": "ventricular partition",
            "function": "separates oxygenated blood in the left ventricle from deoxygenated blood in the right ventricle",
            "relation": "consists of a thin membranous upper portion and a thick muscular lower portion housing bundle branches",
            "clinical": "ventricular septal defects permit left-to-right shunting and may cause volume overload of the lungs",
            "followup": "What hemodynamic shunt develops across an unrepaired membranous ventricular septal defect?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "pericardium",
            "alt": "pericardial sac",
            "function": "anchors the heart within the mediastinum, reduces friction during contraction, and limits acute overdistension",
            "relation": "comprises a tough outer fibrous layer and an inner serous layer enclosing the pericardial cavity",
            "clinical": "rapid fluid accumulation inside the pericardial cavity causes cardiac tamponade and impaired filling",
            "followup": "How does cardiac tamponade compromise ventricular filling and arterial blood pressure?",
            "difficulty": "Advanced",
        },
        {
            "structure": "pulmonary trunk",
            "alt": "pulmonary arterial trunk",
            "function": "carries deoxygenated blood from the right ventricle to the left and right pulmonary arteries",
            "relation": "ascends anterior to the ascending aorta before bifurcating beneath the aortic arch",
            "clinical": "a large saddle thrombus at its bifurcation causes acute pulmonary embolism and right heart strain",
            "followup": "Why does a massive pulmonary embolus acutely elevate right ventricular afterload?",
            "difficulty": "Basic",
        },
    ],
    "Respiratory System": [
        {
            "structure": "trachea",
            "alt": "windpipe",
            "function": "conducts air between the larynx and primary bronchi while remaining patent via C-shaped hyaline cartilage rings",
            "relation": "lies anterior to the esophagus and extends from C6 to the carina at the T4 to T5 sternal angle",
            "clinical": "deviated trachea can indicate tension pneumothorax shifting mediastinal structures away from the affected side",
            "followup": "What clinical condition causes the trachea to shift toward the contralateral hemithorax?",
            "difficulty": "Basic",
        },
        {
            "structure": "alveoli",
            "alt": "air sacs",
            "function": "provide the vast thin-walled surface area required for passive diffusion of oxygen and carbon dioxide",
            "relation": "are surrounded by dense pulmonary capillary networks and lined by type I and surfactant-secreting type II pneumocytes",
            "clinical": "deficiency of pulmonary surfactant in premature infants causes alveolar collapse and respiratory distress syndrome",
            "followup": "How does reduced surfactant alter surface tension and lung compliance inside the alveoli?",
            "difficulty": "Basic",
        },
        {
            "structure": "diaphragm",
            "alt": "thoracoabdominal partition",
            "function": "serves as the primary muscle of inspiration by contracting downward to expand thoracic volume",
            "relation": "separates the thoracic and abdominal cavities and receives motor innervation from the phrenic nerves C3 to C5",
            "clinical": "unilateral phrenic nerve injury causes paradoxical upward movement of the paralyzed hemidiaphragm during inspiration",
            "followup": "What respiratory deficit results from a complete lesion of the right phrenic nerve?",
            "difficulty": "Basic",
        },
        {
            "structure": "right main bronchus",
            "alt": "right primary bronchus",
            "function": "delivers inhaled air from the tracheal carina directly to the three lobes of the right lung",
            "relation": "is wider, shorter, and more vertical than the left main bronchus",
            "clinical": "aspirated foreign bodies lodge much more frequently in the right main bronchus and inferior lobe",
            "followup": "Why are aspirated foreign objects more likely to enter the right bronchial tree?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "pleural cavity",
            "alt": "intrapleural space",
            "function": "maintains negative intrapleural pressure and holds lubricating serous fluid so lungs glide smoothly",
            "relation": "lies between the visceral pleura adhering to lung tissue and the parietal pleura lining the thoracic wall",
            "clinical": "entry of air into this space produces a pneumothorax that collapses the ipsilateral lung",
            "followup": "How does loss of negative intrapleural pressure lead to lung collapse during pneumothorax?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "larynx",
            "alt": "voice box",
            "function": "protects the lower airway during swallowing, regulates airflow, and produces phonation through vocal folds",
            "relation": "sits between the pharynx and trachea opposite cervical vertebrae C3 through C6",
            "clinical": "recurrent laryngeal nerve injury causes hoarseness or airway obstruction due to vocal fold paralysis",
            "followup": "What voice or airway symptom arises following unilateral recurrent laryngeal nerve injury?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "carina",
            "alt": "tracheal bifurcation ridge",
            "function": "marks the division of the trachea into right and left main bronchi and triggers a potent cough reflex",
            "relation": "is located at the level of the sternal angle around T4 to T5 and has dense sensory innervation",
            "clinical": "widening and blunting of the carina on imaging suggests subcarinal lymphadenopathy or left atrial enlargement",
            "followup": "What pathological process causes blunting and widening of the carinal angle on chest imaging?",
            "difficulty": "Advanced",
        },
        {
            "structure": "epiglottis",
            "alt": "elastic laryngeal lid",
            "function": "folds posteriorly during swallowing to divert food and liquids toward the esophagus instead of the airway",
            "relation": "is a leaf-shaped elastic cartilage attached to the inner aspect of the thyroid cartilage",
            "clinical": "acute epiglottitis causes rapid supraglottic swelling, stridor, and life-threatening airway compromise",
            "followup": "Why does acute inflammation of the epiglottis present as an immediate airway emergency?",
            "difficulty": "Basic",
        },
        {
            "structure": "pulmonary hilum",
            "alt": "lung root gateway",
            "function": "transmits the main bronchus, pulmonary vessels, bronchial vessels, lymphatics, and nerves into each lung",
            "relation": "lies on the mediastinal surface of the lung encircled by a cuff of pleural reflection",
            "clinical": "enlarged hilar shadows on chest radiographs may reflect sarcoidosis, lymphoma, or primary lung carcinoma",
            "followup": "Which structures normally pass through the pulmonary hilum and contribute to hilar enlargement?",
            "difficulty": "Advanced",
        },
        {
            "structure": "paranasal sinuses",
            "alt": "pneumatic skull cavities",
            "function": "lighten the facial skeleton, humidify inspired air, and contribute resonance to speech",
            "relation": "surround the nasal cavity within the frontal, maxillary, ethmoid, and sphenoid bones and drain into meatuses",
            "clinical": "obstruction of the maxillary sinus ostium predisposes patients to persistent bacterial sinusitis",
            "followup": "Why is the maxillary sinus particularly prone to fluid retention and recurrent infection?",
            "difficulty": "Intermediate",
        },
    ],
    "Nervous System": [
        {
            "structure": "cerebellum",
            "alt": "hindbrain coordinator",
            "function": "coordinates voluntary motor accuracy, posture, equilibrium, and motor learning via error correction",
            "relation": "occupies the posterior cranial fossa beneath the tentorium cerebelli posterior to the pons and medulla",
            "clinical": "unilateral cerebellar hemisphere lesions produce ipsilateral ataxia, dysmetria, and intention tremor",
            "followup": "Why do cerebellar hemisphere lesions cause coordination deficits on the ipsilateral side of the body?",
            "difficulty": "Basic",
        },
        {
            "structure": "internal capsule",
            "alt": "subcortical white matter tract",
            "function": "carries dense ascending sensory and descending corticospinal motor fibers between the cortex and brainstem",
            "relation": "passes between the thalamus and caudate nucleus medially and the lentiform nucleus laterally",
            "clinical": "a small lacunar infarct in the posterior limb produces pure contralateral hemiparesis",
            "followup": "What neurological deficit results from a lacunar stroke in the posterior limb of the internal capsule?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "brachial plexus",
            "alt": "upper limb nerve network",
            "function": "provides motor and sensory innervation to the upper extremity from cervical roots C5 through T1",
            "relation": "emerges between the anterior and middle scalene muscles before traversing the axilla",
            "clinical": "superior trunk traction injury causes Erb-Duchenne palsy with the classic waiter's tip posture",
            "followup": "Which spinal nerve roots are injured in Erb-Duchenne palsy causing loss of shoulder abduction?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "circle of willis",
            "alt": "cerebral arterial circle",
            "function": "creates collateral anastomoses between the internal carotid and vertebrobasilar circulations",
            "relation": "surrounds the optic chiasm and pituitary stalk at the base of the brain inside the subarachnoid space",
            "clinical": "saccular berry aneurysms most commonly rupture here causing acute subarachnoid hemorrhage",
            "followup": "What severe intracranial emergency occurs when a berry aneurysm ruptures in the circle of Willis?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "corpus callosum",
            "alt": "interhemispheric commissure",
            "function": "connects homologous regions of the left and right cerebral hemispheres for integrated cognition",
            "relation": "forms the roof of the lateral ventricles and comprises the rostrum, genu, body, and splenium",
            "clinical": "surgical sectioning reduces refractory seizure spread but can produce disconnection syndromes",
            "followup": "What functional consequence occurs when communication across the corpus callosum is interrupted?",
            "difficulty": "Basic",
        },
        {
            "structure": "sciatic nerve",
            "alt": "posterior thigh nerve",
            "function": "supplies motor innervation to the posterior thigh and entire lower leg and foot via its terminal branches",
            "relation": "arises from lumbosacral roots L4 to S3 and exits the pelvis beneath the piriformis muscle",
            "clinical": "compression from disc herniation or gluteal injection causes radiating pain, foot drop, and numbness",
            "followup": "Which muscular weakness results when the common fibular component of the sciatic nerve is damaged?",
            "difficulty": "Basic",
        },
        {
            "structure": "medulla oblongata",
            "alt": "myelencephalon",
            "function": "regulates vital autonomic centers for respiration, heart rate, blood pressure, swallowing, and vomiting",
            "relation": "links the pons above with the spinal cord at the foramen magnum and contains the pyramidal decussation",
            "clinical": "lateral medullary syndrome produces dysphagia, vertigo, ipsilateral Horner syndrome, and crossed sensory loss",
            "followup": "Why does occlusion of the posterior inferior cerebellar artery cause crossed pain and temperature deficits?",
            "difficulty": "Advanced",
        },
        {
            "structure": "hippocampus",
            "alt": "medial temporal archicortex",
            "function": "consolidates declarative episodic memories and supports spatial navigation",
            "relation": "lies within the medial temporal lobe forming the floor of the temporal horn of the lateral ventricle",
            "clinical": "early bilateral degeneration in Alzheimer disease impairs new memory formation",
            "followup": "What specific memory deficit appears first following bilateral hippocampal damage?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "facial nerve",
            "alt": "cranial nerve vii",
            "function": "innervates muscles of facial expression, carries anterior tongue taste, and drives lacrimation and salivation",
            "relation": "exits the skull through the stylomastoid foramen and courses inside the parotid gland",
            "clinical": "lower motor neuron palsy causes complete ipsilateral paralysis of both upper and lower facial muscles",
            "followup": "How can you distinguish a lower motor neuron facial nerve lesion from a cortical stroke?",
            "difficulty": "Advanced",
        },
        {
            "structure": "choroid plexus",
            "alt": "csf secretory epithelium",
            "function": "produces the majority of cerebrospinal fluid that cushions the brain and regulates chemical homeostasis",
            "relation": "projects into the lateral, third, and fourth ventricles from vascular pia mater tufts",
            "clinical": "obstruction of cerebrospinal fluid outflow downstream produces non-communicating hydrocephalus",
            "followup": "What condition develops when cerebrospinal fluid flow is blocked at the cerebral aqueduct?",
            "difficulty": "Advanced",
        },
    ],
    "Musculoskeletal System": [
        {
            "structure": "rotator cuff",
            "alt": "musculotendinous shoulder cuff",
            "function": "stabilizes the humeral head dynamically within the shallow glenoid cavity during arm movements",
            "relation": "comprises the supraspinatus, infraspinatus, teres minor, and subscapularis tendons wrapping the shoulder joint",
            "clinical": "supraspinatus tendon tearing impairs initiation of shoulder abduction and causes subacromial pain",
            "followup": "Which rotator cuff tendon is most frequently torn during repetitive overhead arm activity?",
            "difficulty": "Basic",
        },
        {
            "structure": "anterior cruciate ligament",
            "alt": "acl knee ligament",
            "function": "prevents anterior translation of the tibia relative to the femur and limits excessive knee rotation",
            "relation": "runs obliquely from the anterior intercondylar area of the tibia to the medial aspect of the lateral femoral condyle",
            "clinical": "non-contact pivoting injury often tears the ligament and produces a positive anterior drawer test",
            "followup": "What knee instability finding appears on physical examination after an anterior cruciate ligament tear?",
            "difficulty": "Basic",
        },
        {
            "structure": "carpal tunnel",
            "alt": "wrist flexor canal",
            "function": "transmits nine digital flexor tendons and the median nerve from the forearm into the hand",
            "relation": "is bounded dorsally by carpal bones and palmarly by the fibrous flexor retinaculum",
            "clinical": "compression of the median nerve causes numbness over the lateral three-and-a-half digits and thenar atrophy",
            "followup": "Which hand muscles undergo wasting in prolonged untreated carpal tunnel syndrome?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "femoral neck",
            "alt": "proximal femur neck",
            "function": "transfers body weight from the hip joint to the femoral shaft while providing leverage for abductors",
            "relation": "receives its main blood supply via retinacular branches of the medial circumflex femoral artery",
            "clinical": "displaced intracapsular fractures frequently disrupt blood supply and lead to avascular necrosis of the femoral head",
            "followup": "Why do displaced femoral neck fractures carry a high risk of avascular necrosis?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "achilles tendon",
            "alt": "calcaneal tendon",
            "function": "transmits force from the gastrocnemius and soleus muscles to produce strong plantarflexion of the foot",
            "relation": "inserts onto the posterior surface of the calcaneal tuberosity",
            "clinical": "complete rupture produces sudden calf pain, inability to stand on tiptoes, and an abnormal Thompson test",
            "followup": "What physical examination sign confirms complete rupture of the calcaneal tendon?",
            "difficulty": "Basic",
        },
        {
            "structure": "intervertebral disc",
            "alt": "spinal fibrocartilage pad",
            "function": "absorbs axial compressive shock and allows controlled flexion, extension, and rotation between vertebrae",
            "relation": "contains a central gel-like nucleus pulposus surrounded by concentric rings of annulus fibrosus",
            "clinical": "posterolateral herniation commonly compresses the traversing spinal nerve root and produces radiculopathy",
            "followup": "Why do lumbar disc herniations usually occur posterolaterally rather than straight posteriorly?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "meniscus",
            "alt": "knee fibrocartilage cushion",
            "function": "deepens the tibial articular surface, distributes joint loads, and enhances knee lubrication and stability",
            "relation": "sits between the femoral condyles and tibial plateau with the medial meniscus firmly attached to the MCL",
            "clinical": "medial meniscal tears are more frequent and heal poorly in the avascular inner white zone",
            "followup": "Why does the inner avascular region of the medial meniscus have limited healing capacity?",
            "difficulty": "Advanced",
        },
        {
            "structure": "sternocleidomastoid",
            "alt": "cervical strap muscle",
            "function": "flexes the neck bilaterally and rotates the chin toward the opposite side when contracting unilaterally",
            "relation": "runs from the sternum and clavicle to the mastoid process and is innervated by the spinal accessory nerve",
            "clinical": "unilateral spasm or shortening results in congenital or acquired torticollis tilting the head",
            "followup": "Which cranial nerve provides motor innervation to the sternocleidomastoid muscle?",
            "difficulty": "Basic",
        },
        {
            "structure": "inguinal canal",
            "alt": "oblique abdominal passage",
            "function": "transmits the spermatic cord in males or round ligament in females through the lower anterior abdominal wall",
            "relation": "extends from the deep inguinal ring to the superficial inguinal ring just above the inguinal ligament",
            "clinical": "weakness of the posterior wall predisposes patients to direct inguinal hernias medial to inferior epigastric vessels",
            "followup": "How are indirect and direct inguinal hernias distinguished relative to the inferior epigastric artery?",
            "difficulty": "Advanced",
        },
        {
            "structure": "deltoid muscle",
            "alt": "shoulder cap muscle",
            "function": "abducts the arm from 15 to 90 degrees and assists flexion and extension of the glenohumeral joint",
            "relation": "originates from the clavicle, acromion, and scapular spine and is supplied by the axillary nerve",
            "clinical": "surgical neck fracture of the humerus can injure the axillary nerve causing deltoid flattening and weak abduction",
            "followup": "What sensory loss accompanies axillary nerve injury after a proximal humeral fracture?",
            "difficulty": "Intermediate",
        },
    ],
    "Digestive System": [
        {
            "structure": "liver",
            "alt": "hepatic gland",
            "function": "synthesizes bile, processes absorbed nutrients, detoxifies xenobiotics, and manufactures plasma proteins",
            "relation": "occupies the right upper quadrant beneath the diaphragm and receives dual blood supply from hepatic artery and portal vein",
            "clinical": "chronic cirrhosis disrupts lobular architecture, causing portal hypertension and ascites",
            "followup": "Which vascular pressure change explains the formation of esophageal varices in cirrhosis?",
            "difficulty": "Basic",
        },
        {
            "structure": "portal vein",
            "alt": "hepatic portal trunk",
            "function": "delivers nutrient-rich venous blood from the gastrointestinal tract and spleen to the hepatic sinusoids",
            "relation": "forms posterior to the pancreatic neck by union of the splenic vein and superior mesenteric vein",
            "clinical": "elevated pressure triggers portosystemic collateral dilation including caput medusae and hemorrhoids",
            "followup": "Which two major venous trunks unite behind the pancreatic neck to form the portal vein?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "pancreas",
            "alt": "mixed digestive gland",
            "function": "secretes bicarbonate and digestive enzymes into the duodenum while releasing insulin and glucagon into blood",
            "relation": "lies retroperitoneally except its tail, with its head cradled inside the C-shaped duodenal curve",
            "clinical": "tumors in the pancreatic head frequently obstruct the common bile duct causing painless obstructive jaundice",
            "followup": "Why does a mass in the head of the pancreas typically cause painless jaundice early in its course?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "duodenum",
            "alt": "proximal small intestine",
            "function": "neutralizes acidic gastric chyme and mixes it with bile and pancreatic enzymes for chemical digestion",
            "relation": "forms a mostly retroperitoneal C-shaped loop receiving the hepatopancreatic ampulla in its descending part",
            "clinical": "posterior duodenal ulcers can erode the gastroduodenal artery causing severe upper gastrointestinal bleeding",
            "followup": "Which artery is at greatest risk of erosion from a deep posterior duodenal ulcer?",
            "difficulty": "Advanced",
        },
        {
            "structure": "gallbladder",
            "alt": "bile storage sac",
            "function": "stores and concentrates hepatic bile before releasing it into the duodenum in response to cholecystokinin",
            "relation": "sits in a fossa on the inferior surface of the liver and connects via the cystic duct to the common bile duct",
            "clinical": "gallstone impaction in the cystic duct causes biliary colic and acute cholecystitis",
            "followup": "Which gastrointestinal hormone triggers gallbladder contraction after a fatty meal?",
            "difficulty": "Basic",
        },
        {
            "structure": "stomach",
            "alt": "gastric reservoir",
            "function": "mechanically churns food and secretes hydrochloric acid, intrinsic factor, and pepsinogen",
            "relation": "extends from the lower esophageal sphincter to the pyloric sphincter in the left upper quadrant",
            "clinical": "loss of parietal cell intrinsic factor prevents vitamin B12 absorption and leads to pernicious anemia",
            "followup": "What hematologic complication develops when gastric parietal cells fail to secrete intrinsic factor?",
            "difficulty": "Basic",
        },
        {
            "structure": "celiac trunk",
            "alt": "foregut arterial axis",
            "function": "supplies oxygenated arterial blood to the abdominal foregut including stomach, liver, gallbladder, and spleen",
            "relation": "arises anteriorly from the abdominal aorta at the level of T12 immediately below the aortic hiatus",
            "clinical": "compression by the median arcuate ligament can cause postprandial epigastric pain and weight loss",
            "followup": "Which three primary arterial branches arise directly from the celiac trunk?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "jejunum",
            "alt": "absorptive small bowel",
            "function": "performs the majority of nutrient absorption through tall plicae circulares and dense intestinal villi",
            "relation": "begins at the duodenojejunal flexure suspended by the ligament of Treitz with fewer arterial arcades than ileum",
            "clinical": "celiac disease flattens villi in the proximal small intestine leading to malabsorption and steatorrhea",
            "followup": "How do the arterial arcades and vasa recta of the jejunum differ structurally from the ileum?",
            "difficulty": "Advanced",
        },
        {
            "structure": "vermiform appendix",
            "alt": "cecal lymphoid pouch",
            "function": "serves as a reservoir of gut-associated lymphoid tissue and beneficial intestinal microbiota",
            "relation": "arises from the posteromedial wall of the cecum near McBurney point in the right lower quadrant",
            "clinical": "luminal obstruction leads to acute appendicitis presenting with periumbilical pain migrating right lower quadrant",
            "followup": "Why does early appendicitis pain start periumbilically before localizing to the right lower quadrant?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "esophagus",
            "alt": "muscular food conduit",
            "function": "transports swallowed food boluses from the pharynx to the stomach via coordinated peristalsis",
            "relation": "descends posterior to the trachea through the mediastinum and pierces the diaphragm at T10",
            "clinical": "chronic acid reflux across the lower esophageal sphincter causes Barrett metaplasia and adenocarcinoma risk",
            "followup": "What histological epithelial change occurs in the distal esophagus during chronic reflux injury?",
            "difficulty": "Basic",
        },
    ],
    "Renal System": [
        {
            "structure": "nephron",
            "alt": "renal functional unit",
            "function": "filters blood plasma, reabsorbs water and essential solutes, and secretes wastes to form urine",
            "relation": "spans the renal cortex and medulla with renal corpuscles in the cortex and collecting segments descending medially",
            "clinical": "progressive nephron loss in chronic kidney disease elevates serum creatinine and causes metabolic acidosis",
            "followup": "What electrolyte and acid-base abnormalities appear as the number of functional nephrons declines?",
            "difficulty": "Basic",
        },
        {
            "structure": "glomerulus",
            "alt": "filtration capillary tuft",
            "function": "generates protein-free plasma ultrafiltrate driven by hydrostatic pressure across the filtration barrier",
            "relation": "sits inside Bowman capsule between the afferent arteriole and the efferent arteriole",
            "clinical": "damage to podocyte foot processes permits massive albuminuria characteristic of nephrotic syndrome",
            "followup": "How does selective efferent arteriolar constriction affect glomerular filtration rate?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "proximal convoluted tubule",
            "alt": "pct renal segment",
            "function": "reabsorbs the bulk of filtered glucose, amino acids, bicarbonate, sodium, and water via brush-border microvilli",
            "relation": "arises immediately from the urinary pole of Bowman capsule inside the renal cortex",
            "clinical": "global transport dysfunction causes Fanconi syndrome with glycosuria, phosphaturia, and acidosis",
            "followup": "Why does proximal tubular necrosis rapidly impair sodium bicarbonate and glucose recovery?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "loop of henle",
            "alt": "nephron loop",
            "function": "establishes the hyperosmotic medullary gradient through countercurrent multiplication to concentrate urine",
            "relation": "dips from the cortex into the renal medulla with a water-permeable descending limb and impermeable thick ascending limb",
            "clinical": "loop diuretics inhibit the NKCC2 cotransporter here preventing sodium reabsorption and medullary concentration",
            "followup": "How does inhibiting the thick ascending limb impair the kidney's ability to concentrate urine?",
            "difficulty": "Advanced",
        },
        {
            "structure": "ureter",
            "alt": "pyeloureteric conduit",
            "function": "propels urine downward from the renal pelvis to the urinary bladder via rhythmic smooth muscle peristalsis",
            "relation": "descends retroperitoneally over the psoas major muscle and has three anatomical constrictions",
            "clinical": "renal calculi frequently obstruct the ureteropelvic junction, pelvic brim crossing, or ureterovesical junction",
            "followup": "At which three anatomical narrowings are kidney stones most likely to become impacted?",
            "difficulty": "Basic",
        },
        {
            "structure": "urinary bladder",
            "alt": "vesical reservoir",
            "function": "stores urine at low pressure using compliant detrusor muscle and expels it during coordinated micturition",
            "relation": "lies behind the pubic symphysis with the smooth trigone formed by ureteric orifices and internal urethral meatus",
            "clinical": "loss of cortical inhibitory control produces detrusor overactivity and urge urinary incontinence",
            "followup": "Which autonomic division drives detrusor contraction during voluntary emptying of the bladder?",
            "difficulty": "Basic",
        },
        {
            "structure": "juxtaglomerular apparatus",
            "alt": "renin regulatory complex",
            "function": "monitors arterial pressure and sodium delivery to regulate renin release and tubuloglomerular feedback",
            "relation": "forms where the macula densa of the distal tubule contacts afferent and efferent arterioles",
            "clinical": "renal artery stenosis stimulates excess renin secretion causing secondary renovascular hypertension",
            "followup": "How does decreased afferent arteriolar perfusion activate the renin-angiotensin-aldosterone system?",
            "difficulty": "Advanced",
        },
        {
            "structure": "renal cortex",
            "alt": "outer kidney parenchyma",
            "function": "houses renal corpuscles, proximal and distal convoluted tubules, and synthesizes erythropoietin",
            "relation": "forms the outer layer beneath the fibrous renal capsule and extends inward as renal columns between pyramids",
            "clinical": "loss of peritubular erythropoietin production leads to normocytic anemia in chronic renal failure",
            "followup": "Why do patients with advanced chronic kidney disease frequently develop normocytic anemia?",
            "difficulty": "Intermediate",
        },
        {
            "structure": "renal vein",
            "alt": "kidney venous outflow",
            "function": "returns filtered venous blood from each kidney directly to the inferior vena cava",
            "relation": "the left renal vein is longer and passes anteriorly between the abdominal aorta and superior mesenteric artery",
            "clinical": "entrapment of the left renal vein causes nutcracker syndrome with hematuria and left gonadal varicocele",
            "followup": "Why is the left renal vein uniquely vulnerable to compression between the aorta and superior mesenteric artery?",
            "difficulty": "Advanced",
        },
        {
            "structure": "internal urethral sphincter",
            "alt": "involuntary bladder neck ring",
            "function": "maintains involuntary resting continence by tonic sympathetic smooth muscle contraction",
            "relation": "surrounds the bladder neck at the inferior apex of the trigone",
            "clinical": "autonomic neuropathy can compromise sphincter closure causing overflow or stress leakage",
            "followup": "How does the innervation of the internal urethral sphincter differ from the external sphincter?",
            "difficulty": "Intermediate",
        },
    ],
}

QUESTION_TEMPLATES = {
    "Basic": [
        "Explain the structure and function of the {structure}.",
        "Where is the {structure} located and what is its main role?",
        "What is the primary anatomical function of the {structure}?",
        "Describe the key relations of the {structure} ({alt}).",
        "How does the {structure} contribute to normal body function?",
    ],
    "Intermediate": [
        "Describe the anatomical relations and clinical importance of the {structure}.",
        "Explain how the structure of the {structure} supports its function.",
        "Outline the blood supply or neural connections and significance of the {structure}.",
        "Correlate the anatomy of the {structure} ({alt}) with its clinical presentation.",
        "Explain the functional anatomy of the {structure} during physiological stress.",
    ],
    "Advanced": [
        "Analyze the clinical consequence of pathology involving the {structure}.",
        "Predict the deficit when the {structure} ({alt}) is injured or obstructed.",
        "Explain the diagnostic significance of anatomical changes at the {structure}.",
        "Differentiate structural vulnerability and clinical signs affecting the {structure}.",
        "Synthesize the relations and pathological correlations of the {structure}.",
    ],
}

CONTEXT_TEMPLATES = [
    "The student explained the function of the {structure}.",
    "During the viva, the student described the {structure} and its {alt}.",
    "The candidate outlined how the {structure} {function}.",
    "The student correctly identified the location and relations of the {structure}.",
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _dedupe_records(records: List[Dict], key: str) -> List[Dict]:
    seen = set()
    out = []
    for r in records:
        norm = _normalize(r[key]).lower()
        if norm not in seen:
            seen.add(norm)
            out.append(r)
    return out


def _stratified_split(records: List[Dict], key: str, seed: int = SEED) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict]] = {}
    for rec in records:
        buckets.setdefault(rec[key], []).append(rec)

    train, val, test = [], [], []
    for label in sorted(buckets.keys()):
        items = list(buckets[label])
        rng.shuffle(items)
        n = len(items)
        n_train = max(1, int(round(0.70 * n)))
        n_val = max(1, int(round(0.15 * n)))
        if n_train + n_val >= n:
            n_val = max(1, n - n_train - 1)
        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def build_datasets(root_dir: str | Path = ".") -> Dict[str, Dict[str, int]]:
    root = Path(root_dir)
    raw_dir = root / "datasets" / "raw"
    proc_dir = root / "datasets" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    encoder_records: List[Dict] = []
    decoder_records: List[Dict] = []
    seq2seq_records: List[Dict] = []

    for body_system, entries in SYSTEM_KNOWLEDGE.items():
        for entry in entries:
            diff = entry["difficulty"]
            # Group question templates so the same underlying phrasing stays varied
            for tmpl in QUESTION_TEMPLATES[diff]:
                q = _normalize(tmpl.format(structure=entry["structure"], alt=entry["alt"]))
                encoder_records.append(
                    {
                        "question": q,
                        "body_system": body_system,
                        "difficulty": diff,
                        "structure": entry["structure"],
                    }
                )
            # Add extra function-focused prompt for better generalization
            encoder_records.append(
                {
                    "question": _normalize(f"Which system includes the {entry['structure']} that {entry['function']}?"),
                    "body_system": body_system,
                    "difficulty": diff,
                    "structure": entry["structure"],
                }
            )

            for ctmpl in CONTEXT_TEMPLATES:
                ctx = _normalize(ctmpl.format(**entry))
                decoder_records.append(
                    {
                        "context": ctx,
                        "followup": _normalize(entry["followup"]),
                        "body_system": body_system,
                        "structure": entry["structure"],
                    }
                )

            # Three distinct passage formulations mapped to crisp revision notes
            passage_1 = _normalize(
                f"The {entry['structure']} (also referred to as the {entry['alt']}) belongs to the {body_system}. "
                f"Anatomically, it {entry['relation']}. "
                f"Its primary role is that it {entry['function']}. "
                f"Clinically, {entry['clinical']}."
            )
            note_1 = _normalize(
                f"Revision Note: The {entry['structure']} {entry['function']}. Clinically, {entry['clinical']}."
            )
            passage_2 = _normalize(
                f"In the {body_system}, the {entry['structure']} {entry['relation']}. "
                f"It is essential because it {entry['function']}. "
                f"During clinical exams remember that {entry['clinical']}."
            )
            note_2 = _normalize(
                f"Revision Note: {entry['structure']} ({body_system}): {entry['function']}. Key clinical note: {entry['clinical']}."
            )
            passage_3 = _normalize(
                f"Students studying the {entry['alt']} should recall that it {entry['function']}. "
                f"Its key anatomical relationship is that it {entry['relation']}. "
                f"Pathology matters because {entry['clinical']}."
            )
            note_3 = _normalize(
                f"Revision Note: The {entry['structure']} {entry['function']}; clinically, {entry['clinical']}."
            )

            for passage, note in [(passage_1, note_1), (passage_2, note_2), (passage_3, note_3)]:
                seq2seq_records.append(
                    {
                        "passage": passage,
                        "revision_note": note,
                        "body_system": body_system,
                        "structure": entry["structure"],
                    }
                )

    encoder_records = _dedupe_records(encoder_records, "question")
    decoder_records = _dedupe_records(decoder_records, "context")
    seq2seq_records = _dedupe_records(seq2seq_records, "passage")

    # Save raw snapshots
    (raw_dir / "encoder_questions_raw.json").write_text(json.dumps(encoder_records, indent=2), encoding="utf-8")
    (raw_dir / "decoder_sequences_raw.json").write_text(json.dumps(decoder_records, indent=2), encoding="utf-8")
    (raw_dir / "summarization_pairs_raw.json").write_text(json.dumps(seq2seq_records, indent=2), encoding="utf-8")

    enc_train, enc_val, enc_test = _stratified_split(encoder_records, "body_system", seed=SEED)
    dec_train, dec_val, dec_test = _stratified_split(decoder_records, "body_system", seed=SEED + 1)
    s2s_train, s2s_val, s2s_test = _stratified_split(seq2seq_records, "body_system", seed=SEED + 2)

    # Verify zero exact leakage across splits
    assert not ({r["question"] for r in enc_train} & {r["question"] for r in enc_test})
    assert not ({r["context"] for r in dec_train} & {r["context"] for r in dec_test})
    assert not ({r["passage"] for r in s2s_train} & {r["passage"] for r in s2s_test})

    summary = {}
    for name, (tr, va, te) in {
        "encoder": (enc_train, enc_val, enc_test),
        "decoder": (dec_train, dec_val, dec_test),
        "seq2seq": (s2s_train, s2s_val, s2s_test),
    }.items():
        (proc_dir / f"{name}_train.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")
        (proc_dir / f"{name}_val.json").write_text(json.dumps(va, indent=2), encoding="utf-8")
        (proc_dir / f"{name}_test.json").write_text(json.dumps(te, indent=2), encoding="utf-8")
        summary[name] = {"train": len(tr), "val": len(va), "test": len(te), "total": len(tr) + len(va) + len(te)}

    label_meta = {
        "body_systems": sorted(SYSTEM_KNOWLEDGE.keys()),
        "difficulties": ["Basic", "Intermediate", "Advanced"],
    }
    (proc_dir / "label_maps.json").write_text(json.dumps(label_meta, indent=2), encoding="utf-8")
    (proc_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    stats = build_datasets(".")
    print("Dataset build complete:", json.dumps(stats, indent=2))
