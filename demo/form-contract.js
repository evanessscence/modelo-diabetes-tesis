/* Contrato de entrada de LabDiabetes. No ejecuta estimaciones ni llamadas HTTP.
   Edad y sexo son obligatorios; las pruebas de laboratorio vacías se envían como null
   y la API exige al menos una con valor. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.LabDiabetesForm = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const fields = Object.freeze([
    { id: 'age', name: 'edad_anios', label: 'Edad', unit: 'años', integer: true, required: true },
    { id: 'gender', name: 'sexo', label: 'Sexo', choices: ['F', 'M'], required: true },
    { id: 'fastingGlucose', name: 'glucemia_ayuno_mg_dl', label: 'Glucemia en ayunas', unit: 'mg/dL' },
    { id: 'hba1c', name: 'hba1c_porcentaje', label: 'HbA1c', unit: '%' },
    { id: 'insulin', name: 'insulina_ayuno_uU_ml', label: 'Insulina en ayunas', unit: 'µU/mL' },
    { id: 'cholesterol', name: 'colesterol_total_mg_dl', label: 'Colesterol total', unit: 'mg/dL' },
    { id: 'hdl', name: 'hdl_mg_dl', label: 'Colesterol HDL', unit: 'mg/dL' },
    { id: 'ldl', name: 'ldl_mg_dl', label: 'Colesterol LDL', unit: 'mg/dL' },
    { id: 'triglycerides', name: 'trigliceridos_mg_dl', label: 'Triglicéridos', unit: 'mg/dL' },
    { id: 'ptog2', name: 'ptog_2h_mg_dl', label: 'PTOG a las 2 horas', unit: 'mg/dL' },
  ].map(field => Object.freeze(field)));

  // Un <input type="number"> con texto no numérico entrega value === ''; se marca
  // aparte para no confundirlo con un campo vacío (que se enviaría como null).
  const BAD_INPUT = Symbol('valor no numérico');

  function collectValues(document) {
    return Object.fromEntries(fields.map(field => {
      const element = document.getElementById(field.id);
      return [field.id, element.validity && element.validity.badInput ? BAD_INPUT : element.value];
    }));
  }

  function buildPayload(values) {
    const payload = {};
    const errors = [];
    fields.forEach(field => {
      const raw = values[field.id];
      const empty = raw == null || (typeof raw === 'string' && raw.trim() === '');
      const error = (type, message) => errors.push({ id: field.id, field: field.name, label: field.label, type, message });
      if (raw === BAD_INPUT) {
        error('finite', 'Ingresa un número válido');
        return;
      }
      if (empty) {
        if (field.required) error('required', 'Dato obligatorio');
        else payload[field.name] = null;
        return;
      }
      if (typeof raw !== 'string') {
        error('type', 'El valor del formulario debe ser texto');
        return;
      }
      const value = raw.trim();
      if (field.choices) {
        if (!field.choices.includes(value)) error('choice', 'Selecciona Femenino o Masculino');
        else payload[field.name] = value;
        return;
      }
      const numericText = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
      const number = Number(value);
      if (!numericText.test(value) || !Number.isFinite(number)) {
        error('finite', 'Ingresa un número finito');
      } else if (field.integer && !Number.isInteger(number)) {
        error('integer', 'Ingresa años enteros');
      } else payload[field.name] = number;
    });
    return { payload: errors.length ? null : payload, errors };
  }

  return Object.freeze({ fields, collectValues, buildPayload, BAD_INPUT });
});
