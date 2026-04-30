document.addEventListener('DOMContentLoaded', () => {
    const symptomsGrid = document.getElementById('symptoms-grid');
    const selectedSymptomsContainer = document.getElementById('selected-symptoms-container');
    const searchInput = document.getElementById('symptom-search');
    const predictBtn = document.getElementById('predict-btn');
    const mainPanel = document.querySelector('.main-panel');
    const resultPanel = document.getElementById('result-panel');
    const resetBtn = document.getElementById('reset-btn');
    const predictedDiseaseEl = document.getElementById('predicted-disease');

    let allSymptoms = [];
    let selectedSymptoms = new Set();

    // Fetch symptoms from API
    async function loadSymptoms() {
        try {
            const response = await fetch('/api/symptoms');
            allSymptoms = await response.json();
            renderSymptoms(allSymptoms);
        } catch (error) {
            console.error('Error loading symptoms:', error);
            symptomsGrid.innerHTML = '<p style="color: var(--danger)">Failed to load symptoms. Please make sure the server is running.</p>';
        }
    }

    // Format symptom string (e.g., "nodal_skin_eruptions" -> "Nodal Skin Eruptions")
    function formatSymptomName(symptom) {
        return symptom.split('_').map(word => word.charAt(0).toUpperCase() + word.slice(1)).join(' ');
    }

    // Render symptoms in grid
    function renderSymptoms(symptomsToRender) {
        symptomsGrid.innerHTML = '';
        
        if (symptomsToRender.length === 0) {
            symptomsGrid.innerHTML = '<p style="color: var(--text-muted); grid-column: 1/-1; text-align: center;">No symptoms found.</p>';
            return;
        }

        symptomsToRender.forEach(symptom => {
            const btn = document.createElement('button');
            btn.className = `symptom-btn ${selectedSymptoms.has(symptom) ? 'active' : ''}`;
            btn.textContent = formatSymptomName(symptom);
            btn.title = formatSymptomName(symptom);
            
            btn.addEventListener('click', () => {
                if (selectedSymptoms.has(symptom)) {
                    selectedSymptoms.delete(symptom);
                    btn.classList.remove('active');
                } else {
                    selectedSymptoms.add(symptom);
                    btn.classList.add('active');
                }
                updateSelectedSymptomsUI();
                checkPredictButton();
            });
            
            symptomsGrid.appendChild(btn);
        });
    }

    // Update the visual tags for selected symptoms
    function updateSelectedSymptomsUI() {
        selectedSymptomsContainer.innerHTML = '';
        
        selectedSymptoms.forEach(symptom => {
            const tag = document.createElement('div');
            tag.className = 'symptom-tag';
            tag.innerHTML = `
                <span>${formatSymptomName(symptom)}</span>
                <span class="remove" data-symptom="${symptom}">&times;</span>
            `;
            selectedSymptomsContainer.appendChild(tag);
        });

        // Add event listeners to remove buttons
        document.querySelectorAll('.remove').forEach(btn => {
            btn.addEventListener('click', (e) => {
                const symptomToRemove = e.target.getAttribute('data-symptom');
                selectedSymptoms.delete(symptomToRemove);
                updateSelectedSymptomsUI();
                renderSymptoms(getFilteredSymptoms(searchInput.value)); // re-render grid to update active state
                checkPredictButton();
            });
        });
    }

    function checkPredictButton() {
        predictBtn.disabled = selectedSymptoms.size === 0;
    }

    function getFilteredSymptoms(query) {
        if (!query) return allSymptoms;
        const lowerQuery = query.toLowerCase();
        return allSymptoms.filter(s => formatSymptomName(s).toLowerCase().includes(lowerQuery));
    }

    // Search functionality
    searchInput.addEventListener('input', (e) => {
        const query = e.target.value;
        renderSymptoms(getFilteredSymptoms(query));
    });

    // Predict functionality
    predictBtn.addEventListener('click', async () => {
        if (selectedSymptoms.size === 0) return;

        // Show loading state
        predictBtn.classList.add('loading');
        predictBtn.disabled = true;

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    symptoms: Array.from(selectedSymptoms)
                }),
            });

            const data = await response.json();
            
            // Artificial delay for smooth animation experience
            setTimeout(() => {
                showResult(data);
                predictBtn.classList.remove('loading');
                predictBtn.disabled = false;
            }, 800);

        } catch (error) {
            console.error('Error predicting:', error);
            alert('An error occurred while analyzing symptoms.');
            predictBtn.classList.remove('loading');
            predictBtn.disabled = false;
        }
    });

    function showResult(data) {
        mainPanel.classList.add('hidden');
        resultPanel.classList.remove('hidden');
        
        predictedDiseaseEl.textContent = data.prediction;
        
        // Optional: show secondary predictions if your API supports probabilities
        // const secondaryContainer = document.getElementById('secondary-predictions');
        // secondaryContainer.innerHTML = '';
        // if (data.probabilities && data.probabilities.length > 1) { ... }
    }

    resetBtn.addEventListener('click', () => {
        resultPanel.classList.add('hidden');
        mainPanel.classList.remove('hidden');
        selectedSymptoms.clear();
        searchInput.value = '';
        updateSelectedSymptomsUI();
        renderSymptoms(allSymptoms);
        checkPredictButton();
    });

    // Initialize
    loadSymptoms();
});
