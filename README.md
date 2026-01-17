
## Clarification regarding the supervised setting
We extended the experiment with an OAS setting where the ratio of normal to anomalous is 30:1 
(equivalent to anomalous accounting for 3%).

<table>
    <tr>
        <th>Dataset</th>
        <th colspan="2">ENZYMES</th>
        <th colspan="2">COLLAB</th>
        <th colspan="2">IMDB-MULTI</th>
        <th colspan="2">MSRC_9</th>
    </tr>
    <tr>
        <th>Method</th>
        <th>AUC</th>
        <th>AUPR</th>
        <th>AUC</th>
        <th>AUPR</th>
        <th>AUC</th>
        <th>AUPR</th>
        <th>AUC</th>
        <th>AUPR</th>
    </tr>
    <tr>    
        <th>OCGIN</th>
        <td>58.04±7.57</td>
        <td>88.25±3.01</td>
        <td>70.94±2.66</td>
        <td>74.50±2.20</td>
        <td>47.72±6.17</td>
        <td>67.80±4.62</td>
        <td>93.67±6.92</td>
        <td>99.36±0.72</td>
    </tr>
    <tr>    
        <th>OCGTL</th>
        <td>57.20±11.33</td>
        <td>87.24±4.85</td>
        <td>69.70±0.87</td>
        <td>73.19±0.73</td>
        <td>47.29±6.88</td>
        <td>68.32±5.15</td>
        <td>94.17±2.36</td>
        <td>99.55±0.13</td>
    </tr>
    <tr>    
        <th>GLocalKD</th>
        <td>54.83±5.52</td>
        <td>21.07±7.03</td>
        <td>52.03±1.00</td>
        <td>51.51±1.20</td>
        <td>55.14±3.25</td>
        <td>37.42±3.07</td>
        <td>69.96±7.55</td>
        <td>22.41±16.55</td>
    </tr>
    <tr>    
        <th>SIGNET</th>
        <td>60.84±6.26</td>
        <td>23.55±3.33</td>
        <td>62.28±4.75</td>
        <td>58.94±5.24</td>
        <td>49.80±3.48</td>
        <td>34.49±3.17</td>
        <td>61.94±18.30</td>
        <td>21.48±16.91</td>
    </tr>
    <tr>    
        <th>iGAD</th>
        <td>51.30±5.30</td>
        <td>83.59±3.09</td>
        <td>43.31±0.91</td>
        <td>53.04±1.20</td>
        <td>50.88±2.25</td>
        <td>67.66±1.21</td>
        <td>93.41±6.04</td>
        <td>99.40±0.59</td>
    </tr>
    <tr>    
        <th>RQGNN</th>
        <td>52.57±4.54</td>
        <td>84.69±3.45</td>
        <td>53.27±3.28</td>
        <td>58.08±2.20</td>
        <td>45.33±4.86</td>
        <td>62.05±3.46</td>
        <td>92.38±5.70</td>
        <td>99.09±0.85</td>
    </tr>
    <tr>    
        <th>GPF</th>
        <td>59.03±2.60</td>
        <td>88.58±1.20</td>
        <td>70.68±4.71</td>
        <td>77.42±3.95</td>
        <td>55.54±1.27</td>
        <td>71.05±1.23</td>
        <td>90.72±6.05</td>
        <td>99.16±0.56</td>
    </tr>
    <tr>    
        <th>EdgePrompt</th>
        <td>58.60±2.83</td>
        <td>88.43±0.70</td>
        <td>72.92±2.57</td>
        <td>78.65±2.50</td>
        <td>57.83±1.47</td>
        <td>72.76±0.69</td>
        <td>94.09±1.52</td>
        <td>99.52±0.13</td>
    </tr>
    <tr>    
        <th>G-GLAD(ours)</th>
        <th>61.61±1.36</th>
        <th>89.69±0.26</th>
        <th>73.91±2.86</th>
        <th>78.95±2.76</th>
        <th>58.83±0.49</th>
        <th>73.55±0.59</th>
        <th>95.10±1.91</th>
        <th>99.58±0.17</th>
    </tr>
</table>

## Case study
MUTAG is a dataset of molecular compounds,used to determine whether a compound exhibits "mutagenicity".
We classify mutagenicity as normal. The visualization results indicate that
the proposed method can indentify some functional groups (e.g. NO<sub>2</sub> and NH<sub>2</sub>) as the key subgraphs in normal graphs,
and the presence of these functional groups is frequently predictive of a molecule's mutagenicity.
For non-mutagenic molecules (anomalous graphs), they lack such functional groups.

![figure](./case_study.png)

## Hyperparameters

| Hyperparameter  | hidden_dim | batch_size | epochs | K  | λ<sub>KL<sub> | λ<sub>AE<sub> | λ<sub>DIV<sub> | learning rate |
|-----------------|------------|------------|--------|----|---------------|---------------|----------------|---------------|
| Default setting | 32         | 16         | 400    | 10 | 1.0           | 1.0           | 1.0            | 0.001         |

## Additional ablation study
We have added ablation study on the IMDB-BINARY dataset, and the experimental results are shown in the table below.
It can be seen that on this dataset, each module consistently improves performance.

| Dateset  | **IMDB-BINARY(CAS)** | COX2(CAS)  | PROTEINS_full(CAS) | ENZYMES(CAS) | COLLAB(CAS) | ENZYMES(OAS) | COLLAB(OAS) |
|----------|----------------------|------------|--------------------|--------------|-------------|--------------|-------------|
| w/o FLAP | **76.67±1.09**       | 71.82±4.66 | 78.02±0.89         | 61.99±1.40   | 73.06±2.96  | 61.32±1.37   | 71.94±1.39  |
| w/o SLAP | **76.82±2.20**       | 71.45±3.31 | 77.25±1.49         | 61.02±1.03   | 72.51±2.77  | 60.01±1.32   | 71.69±2.56  |
| w/o Ldiv | **76.64±1.19**       | 72.16±2.71 | 78.11±0.28         | 61.58±1.26   | 72.94±2.10  | 60.94±1.71   | 74.27±4.03  |
| w/o GAP  | **76.08±3.17**       | 70.81±0.83 | 76.22±1.03         | 60.91±1.45   | 70.51±3.43  | 60.70±0.61   | 71.67±4.16  |
| w/o SBNE | **77.34±0.63**       | 72.86±2.75 | 77.40±1.20         | 61.20±0.26   | 69.71±4.44  | 61.34±0.77   | 69.21±3.99  |
| w/o both | **74.38±2.47**       | 69.61±3.52 | 74.70±1.48         | 60.04±1.90   | 65.02±6.72  | 59.35±1.76   | 63.66±4.36  |
| G-GLAD   | **77.54±1.42**       | 73.67±3.80 | 78.55±0.39         | 62.85±2.07   | 75.00±3.02  | 62.17±2.31   | 76.95±2.32  |

## Additional runtime result on REDDIT-BINARY
We have added a time efficiency analysis on the REDDIT-BINARY dataset, 
and the experimental results are shown in the table below. 
As shown, G-GLAD still achieves competitive runtime performance. 
Specially, iGAD requires a large amount of memory resources, 
and there is an OOM issue on this dataset; RQGNN still requires substantially longer runtime, 
likely due to the high computational cost of graph spectral operations; 
the time required for GLocalKD has significantly increased, 
which may be due to its local knowledge distillation framework including dual model optimization 
and multi-level local sampling mechanism, coupled with the large scale of REDDIT-BINARY graph, 
resulting in a significant increase in forward and distillation computational overhead.

REDDIT-BINARY

| Baseline               | OCGIN | OCGTL | GLocalKD | SIGNET | iGAD | RQGNN | GPF  | EdgePrompt | G-GLAD |
|------------------------|-------|-------|----------|--------|------|-------|------|------------|--------|
| Time cost (in seconds) | 0.41  | 1.19  | 25.21    | 0.78   | OOM  | 9.96  | 0.46 | 0.51       | 0.97   |

COLLAB

| Baseline               | OCGIN | OCGTL | GLocalKD | SIGNET | iGAD | RQGNN | GPF  | EdgePrompt | G-GLAD |
|------------------------|-------|-------|----------|--------|------|-------|------|------------|--------|
| Time cost (in seconds) | 1.11  | 2.26  | 1.06     | 2.63   | 0.35 | 5.11  | 1.35 | 1.26       | 1.45   |



