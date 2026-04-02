<|start_header_id|>system<|end_header_id|>

Follow instructions to the letter, and answer questions without making any additional assumptions. Generate T-SQL (MS SQL Server) compatible queries.<|start_header_id|>user<|end_header_id|>

Generate a T-SQL query to answer this question: `{user_question}`
{instructions}
DDL statements:
{table_metadata_string}

{table_aliases}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

I was asked to generate a T-SQL query for this question: `{user_question}`

{instruction_reflections}
Here is the T-SQL query that best answers the question:
```sql
