import docx
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

def update_docx(file_path):
    doc = docx.Document(file_path)
    
    # 1. Implementation Environment
    stage_2_idx = -1
    for i, para in enumerate(doc.paragraphs):
        if "Stage 2" in para.text and "Global VM Profiling" in para.text:
            stage_2_idx = i
            break
            
    if stage_2_idx != -1:
        p1 = doc.paragraphs[stage_2_idx].insert_paragraph_before()
        r1 = p1.add_run("Implementation Environment")
        r1.bold = True
        
        p2 = doc.paragraphs[stage_2_idx].insert_paragraph_before()
        p2.add_run("The feature engineering pipeline was implemented in Python using the Pandas, NumPy, and Scikit-learn libraries. Data visualization was performed using Matplotlib and Seaborn. All experiments were executed on a system equipped with an Intel Core i7 processor, 16 GB RAM, running Windows 11. The use of vectorized dataframe operations enabled efficient processing of the 10.5 million telemetry records without requiring distributed computing infrastructure.\n")

    # 2. EDA Summary Table
    dataset_desc_idx = -1
    for i, para in enumerate(doc.paragraphs):
        if "IV. DATASET DESCRIPTION" in para.text:
            dataset_desc_idx = i
            break
            
    if dataset_desc_idx != -1:
        target_idx = dataset_desc_idx
        for i in range(dataset_desc_idx, len(doc.paragraphs)):
            if "Table III summarizes" in doc.paragraphs[i].text:
                target_idx = i
                break
                
        p_table = doc.paragraphs[target_idx].insert_paragraph_before()
        p_table.add_run("\nBasic Dataset Statistics:\n").bold = True
        
        table = doc.add_table(rows=1, cols=2)
        try:
            table.style = 'Table Grid'
        except KeyError:
            try: 
                table.style = 'Normal Table'
            except: pass

        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = 'Metric'
        hdr_cells[1].text = 'Value'
        
        rows_data = [
            ("Number of VMs", "1250"),
            ("Monitoring duration", "30 days"),
            ("Sampling interval", "5 minutes"),
            ("Records per VM per day", "288"),
            ("Total records", "~10.5 million"),
            ("Key metrics", "CPU usage, Memory usage, Disk I/O, Network throughput")
        ]
        
        for metric, val in rows_data:
            row_cells = table.add_row().cells
            row_cells[0].text = metric
            row_cells[1].text = val
            
        p_table._p.addnext(table._tbl)

    # 3. Pipeline Figure
    stage_1_idx_again = -1
    for i, para in enumerate(doc.paragraphs):
        if "Stage 1" in para.text and "Data Ingestion" in para.text:
            stage_1_idx_again = i
            break
            
    if stage_1_idx_again != -1:
        p_fig = doc.paragraphs[stage_1_idx_again].insert_paragraph_before()
        flowchart = "Raw Bitbrains Logs\n        ↓\nData Ingestion\n        ↓\nVM Profiling & Workload Taxonomy\n        ↓\nData Preprocessing\n        ↓\nFeature Engineering\n        ↓\nFeature Scaling\n        ↓\nOperational Risk Analysis\n        ↓\nModel-Ready Dataset"
        r_flow = p_fig.add_run(flowchart)
        p_fig.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        p_cap = doc.paragraphs[stage_1_idx_again].insert_paragraph_before()
        r_cap = p_cap.add_run("\nFigure X: Feature Engineering Pipeline for Cloud Workload Forecasting\n")
        r_cap.bold = True
        p_cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 4. Limitations
    ref_idx = -1
    for i, para in enumerate(doc.paragraphs):
        if "REFERENCES" in para.text:
            ref_idx = i
            break
            
    if ref_idx != -1:
        p_limit = doc.paragraphs[ref_idx].insert_paragraph_before()
        p_limit.add_run("\nLimitations\n").bold = True
        
        p_limit2 = doc.paragraphs[ref_idx].insert_paragraph_before()
        p_limit2.add_run("While the Bitbrains dataset provides valuable real-world telemetry, it represents workloads from a single commercial datacenter collected in 2013. Modern cloud environments may exhibit different workload characteristics due to containerization, serverless architectures, and GPU-intensive workloads. Future work should validate the proposed pipeline on newer datasets such as Google Cluster Trace or Alibaba Cluster Trace.\n")

    doc.save("Research_Paper_IEEE_Final.docx")
    print("Document successfully overwritten in-place.")

if __name__ == "__main__":
    update_docx("Research_Paper_IEEE_Final.docx")
