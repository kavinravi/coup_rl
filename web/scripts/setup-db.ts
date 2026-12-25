/** Create the tables in the database at DATABASE_URL. Safe to run again: it only adds what is missing. */
import { neon } from "@neondatabase/serverless";
import { SCHEMA } from "../lib/db.ts";

const url = process.env.DATABASE_URL;
if (!url) throw new Error("Set DATABASE_URL first, for example with: node --env-file=.env.neon scripts/setup-db.ts");
const sql = neon(url);
for (const s of SCHEMA) await sql.query(s);
const tables = await sql.query("select table_name from information_schema.tables where table_schema = 'public' order by 1");
console.log("Tables:", tables.map((t) => t.table_name).join(", "));
