create table public.predictions (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null default auth.uid() references auth.users on delete cascade,
  class_index int not null check (class_index between 0 and 4),
  label text not null,
  confidence real not null check (confidence between 0 and 1),
  probabilities jsonb not null,
  image_path text not null,
  created_at timestamptz not null default now()
);
alter table public.predictions enable row level security;
create policy "read own" on public.predictions for select to authenticated using (user_id = auth.uid());
create policy "insert own" on public.predictions for insert to authenticated with check (user_id = auth.uid());
grant select, insert on public.predictions to authenticated;

insert into storage.buckets (id, name, public) values ('retinas', 'retinas', false);
create policy "upload own" on storage.objects for insert to authenticated
  with check (bucket_id = 'retinas' and (storage.foldername(name))[1] = auth.uid()::text);
create policy "view own" on storage.objects for select to authenticated
  using (bucket_id = 'retinas' and (storage.foldername(name))[1] = auth.uid()::text);
