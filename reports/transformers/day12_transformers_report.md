\# Day 12 - Transformers Pipeline Usage



\## 1. Project Overview



Implemented a Hugging Face Transformers text generation

pipeline for the Hospital Appointment Booking system.



The system generates draft appointment reminders using

the FLAN-T5-small language model.



\## 2. Model Details



\- Model: google/flan-t5-small

\- Framework: Hugging Face Transformers

\- Pipeline: text2text-generation

\- Execution device: CPU

\- Maximum input length: 512 tokens

\- Maximum new tokens: 100



\## 3. Implementation



Created an AppointmentTextGenerator class with:



\- External JSON configuration

\- Lazy model loading

\- Input validation

\- Token length validation

\- Text generation

\- Output validation

\- Safe template fallback

\- Generation time measurement

\- Error handling



\## 4. Real Execution Results



\- Model: google/flan-t5-small

\- Device: CPU

\- Generation time: 0.9282 seconds

\- Output source: template\_fallback

\- Booking confirmed: False



The model produced unreliable output during this test.

The validation mechanism rejected the output and used

a safe template containing the original appointment details.



\## 5. Testing Results



\- Transformers unit tests: 10 passed

\- Complete project tests: 68 passed

\- Long input validation: Passed

\- Invalid input handling: Passed

\- Empty model response handling: Passed

\- Safe fallback validation: Passed



\## 6. Trade-offs



Advantages:

\- Uses a pretrained language model.

\- Supports natural-language text generation.

\- Runs locally on CPU after model download.

\- Model configuration is stored outside source code.

\- Safe fallback protects appointment information.



Limitations:

\- CPU inference can be slower than GPU inference.

\- Small models may generate unreliable responses.

\- Model downloads require internet access initially.

\- Generated text requires validation before use.



\## 7. Future Improvements



\- Evaluate larger instruction-tuned models.

\- Improve prompt engineering.

\- Add stronger output validation.

\- Add multilingual appointment reminders.

\- Optimize CPU inference.

\- Integrate the pipeline with the booking interface.



\## 8. Conclusion



Successfully implemented a Hugging Face Transformers

pipeline for hospital appointment reminder drafts.



All 68 project tests passed. Real model execution was

verified, and the safe fallback prevented unreliable

model output from being treated as a confirmed booking.
