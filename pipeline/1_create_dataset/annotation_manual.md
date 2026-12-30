# Anotační manuál – rozpoznávání intentů zákaznické podpory Alzy

## 1. Účel a rozsah

Cílem manuálu je sjednotit postup při přiřazování českých zákaznických výpovědí ke třídám (intentům) definovaným v souboru [intents_tree.py](intents_tree.py). Intent vyjadřuje záměr uživatele, tedy to, čeho chce svým požadavkem dosáhnout.

Taxonomie obsahuje 56 zákaznických intentů v pěti hlavních kategoriích a jednu zvláštní třídu `oos` (out-of-scope) pro výpovědi mimo doménu. Doménou je v tomto projektu zákaznická podpora Alzy, včetně souvisejících produktových dotazů, služeb a nákupů.

Manuál je určen pro ruční anotaci a následnou kontrolu syntetických dat. Uložená syntetická data byla generována s předem zadanými intenty; jejich štítky tedy vznikly při generování, nikoli nezávislou ruční anotací. Tento manuál je dodatečně připravený návrh pravidel pro kontrolu a další tvorbu sady. Jeho vytvoření samo o sobě neznamená, že byly existující výpovědi ručně ověřeny nebo že byla změřena mezianotátorská shoda.

Příklady v manuálu jsou nově vytvořené ilustrační výpovědi, nikoli citace z datasetu. Mohou být kratší než rozsah 15–60 slov používaný při syntetickém generování; délka není rozhodovacím kritériem pro anotaci. Popisy se týkají záměru zákazníka, nikoli skutečných obchodních podmínek Alzy.

## 2. Obecná pravidla anotace

1. Anotační jednotkou je celá zákaznická zpráva, i když obsahuje několik vět.
2. U jednoznačné výpovědi se přiřazuje právě jeden koncový intent. Hlavní kategorie se odvodí z taxonomie, neanotuje se samostatně.
3. Rozhoduje hlavní požadavek zákazníka, nikoli jednotlivá klíčová slova nebo zmíněný produkt.
4. Zdvořilost, hovorový styl, překlepy, chybějící diakritika ani naléhavost nemění intent.
5. Posuzuje se pouze dostupný text. Anotátor si nesmí domýšlet stav objednávky, použitou službu, sekci webu ani kontext předchozí konverzace.
6. Konkrétní intent má přednost před obecným, pokud jsou jeho podmínky v textu splněny.
7. Nejasný zákaznický požadavek není automaticky OOS. Takový vzorek se odloží k revizi.
8. Při kontrole již označených dat je vhodné nejprve určit intent bez zobrazení původního štítku a poté jej porovnat s původním štítkem.

Například následující výpovědi vyjadřují stejný intent `order_invoice_request`, přestože mají různý styl:

- „Dobrý den, prosím o zaslání faktury.“
- „Hele, můžete mi poslat fakturu?“
- „potreboval bych poslat fakturu“

## 3. Postup anotace

1. Přečíst celou zprávu a určit, co uživatel požaduje.
2. Posoudit, zda výpověď souvisí s doménou.
3. Najít odpovídající hlavní kategorii a její koncový intent.
4. Při záměně dvou či více tříd použít rozhodovací pravidla z oddílu 5.
5. Zaznamenat identifikátor koncového intentu a příslušnou hlavní kategorii.
6. Pokud zprávu nelze jednoznačně zařadit, označit ji k ruční revizi a stručně zaznamenat důvod. Do čisté sady ji zatím nezařazovat.

### Formát záznamu

Výsledné anotace odpovídají současnému formátu JSONL (jeden objekt na řádek):

```json
{"text":"K objednávce mi nepřišla faktura, můžete mi ji poslat?","intent_id":"order_invoice_request","main_intent":"orders_and_payments"}
```

U syntetických výpovědí se navíc zachovávají existující pole `provider` a `model`. Případné poznámky k ruční revizi (např. sporné štítky) je vhodné ukládat odděleně, aby se neměnil formát stávající pipeline.

## 4. Definice všech intentů

Pro každý intent je uveden název, identifikátor, podmínka přiřazení a dvojice příkladů. Negativní příklad patří do jiné třídy a pomáhá určit hranici daného intentu.

### 4.1 Objednávky a platby — `orders_and_payments`

Zákazník řeší objednávku, její úhradu, doručení nebo související doklady. Počet koncových intentů: 11.

#### Zaslání faktury nebo dobropisu — `order_invoice_request`

- **Kdy přiřadit:** Požadavek na vystavení, opětovné zaslání nebo získání faktury či dobropisu. Rozhodující je získání dokladu.
- **Pozitivní příklad:** „K objednávce mi nepřišla faktura, můžete mi ji poslat?“
- **Negativní příklad:** Kdy bude proplacen můj dobropis? → `order_invoice_or_credit_note_payment`.

#### Změna nebo prodloužení objednávky — `order_change_or_extension`

- **Kdy přiřadit:** Požadavek na změnu již vytvořené objednávky (např. položky, údaje, způsob doručení) nebo prodloužení lhůty k vyzvednutí objednávky.
- **Pozitivní příklad:** „Můžete mi prodloužit rezervaci objednávky do pátku?“
- **Negativní příklad:** Zmeškal jsem vyzvednutí vyřízené reklamace v AlzaBoxu. → `claim_alzabox_pickup_expired`.

#### Zpožděná objednávka — `order_delay`

- **Kdy přiřadit:** Objednávka nedorazila v očekávaném termínu a zákazník žádá informaci o zpoždění nebo nový termín.
- **Pozitivní příklad:** „Zásilka měla dorazit včera, kdy ji skutečně dostanu?“
- **Negativní příklad:** Jaké způsoby doručení nabízíte? → `order_delivery_options`.

#### Úhrada faktury nebo dobropisu — `order_invoice_or_credit_note_payment`

- **Kdy přiřadit:** Úhrada faktury nebo vyplacení částky z výslovně uvedeného dobropisu. Nejde pouze o zaslání dokumentu.
- **Pozitivní příklad:** „Vystavili jste mi dobropis, kdy mi bude jeho částka vyplacena?“
- **Negativní příklad:** Můžete mi dobropis znovu poslat e-mailem? → `order_invoice_request`.

#### Vrácení platby — `order_payment_refund`

- **Kdy přiřadit:** Vrácení již zaplacené částky, např. po zrušení objednávky, bez požadavku na proplacení konkrétního dobropisu.
- **Pozitivní příklad:** „Zrušil jsem zaplacenou objednávku, kdy mi přijdou peníze zpět?“
- **Negativní příklad:** Jak mám uhradit vystavenou fakturu? → `order_invoice_or_credit_note_payment`.

#### Možnosti dopravy — `order_delivery_options`

- **Kdy přiřadit:** Dotaz na dostupné možnosti, cenu nebo podmínky doručení a vyzvednutí zboží.
- **Pozitivní příklad:** „Lze notebook doručit do AlzaBoxu místo na adresu?“
- **Negativní příklad:** Objednávka už má dva dny zpoždění. → `order_delay`.

#### Nákup na třetinku — `order_pay_in_three`

- **Kdy přiřadit:** Zákazník chce při konkrétním nákupu zvolit úhradu na tři části, zejména při vytváření objednávky či výběru platební metody.
- **Pozitivní příklad:** „Jak v košíku zapnu platbu za telefon na tři části?“
- **Negativní příklad:** Jaké jsou obecné podmínky služby Nákup na třetinku? → `services_pay_in_three`.

#### Elektronický obsah — `order_digital_content`

- **Kdy přiřadit:** Doručení nebo aktivace zakoupeného digitálního produktu, licence či přístupového kódu.
- **Pozitivní příklad:** „Zaplatil jsem elektronickou licenci, ale stále mi nepřišel aktivační klíč.“
- **Negativní příklad:** Jaký software byste mi doporučili na úpravu fotografií? → `other_alzee_product_advice`.

#### Chci nakoupit na firmu — `order_business_purchase`

- **Kdy přiřadit:** Vytvoření konkrétní objednávky na firmu a zadání firemních fakturačních údajů pro tento nákup.
- **Pozitivní příklad:** „Jak při dokončení objednávky zadám IČO na fakturu?“
- **Negativní příklad:** Kde si do profilu uložím firemní údaje pro budoucí nákupy? → `account_business_purchase`.

#### Pronájem mobilů a počítačů (Alza NEO) — `order_device_rental`

- **Kdy přiřadit:** Zahájení konkrétní objednávky pronájmu zařízení přes Alza NEO, zejména žádost nebo postup v košíku.
- **Pozitivní příklad:** „Chci si objednat pronájem tohoto notebooku přes NEO, jak dokončím objednávku?“
- **Negativní příklad:** Jak probíhá ukončení již sjednaného pronájmu? → `services_device_rental`.

#### Nákup na splátky — `order_installment_purchase`

- **Kdy přiřadit:** Nákup zboží na splátky nebo sjednání tohoto financování; nejde o výslovný nákup na třetinku ani o pronájem.
- **Pozitivní příklad:** „Chci koupit televizi na dvanáct měsíčních splátek, jak mám postupovat?“
- **Negativní příklad:** Jak při objednávce rozdělím platbu přesně na tři části? → `order_pay_in_three`.

### 4.2 Služby — `services`

Zákazník řeší sjednání, využívání nebo ukončení doplňkových služeb Alzy. Počet koncových intentů: 18.

#### AlzaPlus+ — `services_alzaplus`

- **Kdy přiřadit:** Aktivace, používání, výhody, obnovení nebo ukončení členství AlzaPlus+.
- **Pozitivní příklad:** „Členství AlzaPlus+ už nepotřebuji, jak ho ukončím?“
- **Negativní příklad:** Jak využiji slevu z programu Alza Benefit? → `services_alza_benefit`.

#### Alza Benefit — `services_alza_benefit`

- **Kdy přiřadit:** Informace o programu Alza Benefit a využívání nebo řešení jeho výhod.
- **Pozitivní příklad:** „Dostal jsem přístup k programu Alza Benefit, jak využiji jeho výhody?“
- **Negativní příklad:** Jak obnovím členství AlzaPlus+? → `services_alzaplus`.

#### Pronájem mobilů a počítačů (Alza Neo) — `services_device_rental`

- **Kdy přiřadit:** Obecné informace o službě pronájmu zařízení nebo správa a ukončení již sjednaného pronájmu.
- **Pozitivní příklad:** „Končí mi pronájem notebooku přes NEO, jak ho mám vrátit?“
- **Negativní příklad:** Kde dokončím novou objednávku pronájmu v košíku? → `order_device_rental`.

#### Prodloužená záruka — `services_extended_warranty`

- **Kdy přiřadit:** Sjednání, rozsah nebo využití výslovně uvedené prodloužené záruky.
- **Pozitivní příklad:** „Mám sjednanou prodlouženou záruku, jak ji uplatním při závadě?“
- **Negativní příklad:** Chci reklamovat vadný výrobek, žádnou doplňkovou službu nezmiňuji. → `claim_defective_goods`.

#### Žádost o odstoupení od smlouvy - služba pojištění — `services_insurance_withdrawal`

- **Kdy přiřadit:** Zákazník chce odstoupit od smlouvy o pojištění. Nejde o uplatnění pojistné události.
- **Pozitivní příklad:** „Chci odstoupit od smlouvy o pojištění telefonu, kam mám poslat žádost?“
- **Negativní příklad:** Telefon se mi rozbil a chci využít pojištění. → `services_damage_and_theft_insurance`.

#### Pojištění proti rozbití a krádeži — `services_damage_and_theft_insurance`

- **Kdy přiřadit:** Informace, sjednání nebo pojistná událost týkající se pojištění zařízení proti rozbití či krádeži.
- **Pozitivní příklad:** „Ukradli mi pojištěný telefon, jak mám nahlásit pojistnou událost?“
- **Negativní příklad:** Chci odstoupit od smlouvy o pojištění. → `services_insurance_withdrawal`.

#### Vrácení zboží do 60 dnů — `services_return_within_sixty_days`

- **Kdy přiřadit:** Dotaz na doplňkovou službu vrácení zboží do 60 dnů nebo její využití; musí být zřejmá souvislost s touto službou.
- **Pozitivní příklad:** „K nákupu mám službu vrácení do 60 dnů, jak ji využiji?“
- **Negativní příklad:** Zboží mi nevyhovuje, jak ho vrátím? → `return_goods`.

#### První spuštění — `services_initial_setup`

- **Kdy přiřadit:** Sjednání nebo využití služby prvního spuštění či základního nastavení zařízení.
- **Pozitivní příklad:** „Objednal jsem si službu prvního spuštění notebooku, jak ji využiji?“
- **Negativní příklad:** Jaký notebook je vhodný na studium? → `other_alzee_product_advice`.

#### Okamžitá výměna — `services_immediate_replacement`

- **Kdy přiřadit:** Sjednání nebo využití výslovně uvedené služby okamžité výměny vadného zboží.
- **Pozitivní příklad:** „Mám službu okamžité výměny a telefon přestal fungovat, jak ji uplatním?“
- **Negativní příklad:** Jak založím běžnou reklamaci rozbitého telefonu? → `claim_defective_goods`.

#### Staré za nové — `services_trade_in`

- **Kdy přiřadit:** Výkup starého zařízení nebo jeho využití při nákupu nového v rámci služby Staré za nové; neřeší se primárně účet pro výplatu.
- **Pozitivní příklad:** „Chci při nákupu nového telefonu využít výkup svého starého telefonu.“
- **Negativní příklad:** Potřebuji opravit číslo účtu pro výplatu z výkupu. → `other_trade_in_bank_account`.

#### Nákup na třetinku — `services_pay_in_three`

- **Kdy přiřadit:** Obecné podmínky a podpora služby Nákup na třetinku, včetně řešení již sjednaných tří plateb.
- **Pozitivní příklad:** „První platbu na třetinku jsem uhradil, kde najdu informace o další platbě?“
- **Negativní příklad:** Jak při vytváření objednávky vyberu platbu na třetinku? → `order_pay_in_three`.

#### Dárkové balení — `services_gift_wrapping`

- **Kdy přiřadit:** Objednání nebo řešení provedení služby dárkového balení.
- **Pozitivní příklad:** „Můžete objednaná sluchátka zabalit jako dárek?“
- **Negativní příklad:** Jaké jsou možnosti dopravy objednaných sluchátek? → `order_delivery_options`.

#### Pojištění zásilky — `services_shipment_insurance`

- **Kdy přiřadit:** Sjednání, podmínky nebo uplatnění pojištění zásilky; požadavek se týká právě pojištění přepravy.
- **Pozitivní příklad:** „Zásilku jsem měl pojištěnou, jak využiji pojištění po jejím poškození?“
- **Negativní příklad:** Přišla mi poničená krabice a chci nahlásit poškození zásilky. → `claim_damaged_shipment`.

#### Montáž vestavného spotřebiče — `services_built_in_appliance_installation`

- **Kdy přiřadit:** Sjednání, změna či řešení provedení montáže vestavného spotřebiče.
- **Pozitivní příklad:** „Chci objednat montáž nové vestavné myčky do kuchyňské linky.“
- **Negativní příklad:** Potřebuji odvést starou myčku. → `old_appliance_collection`.

#### Instalace TV na zeď — `services_tv_wall_mounting`

- **Kdy přiřadit:** Sjednání nebo řešení služby instalace televizoru na zeď.
- **Pozitivní příklad:** „Mohu si k televizi objednat její montáž na zeď?“
- **Negativní příklad:** Který nástěnný držák se hodí k mé televizi? → `other_alzee_product_advice`.

#### Solární elektrárny — `services_solar_power_systems`

- **Kdy přiřadit:** Informace o nabídce nebo podpora týkající se služby solárních elektráren.
- **Pozitivní příklad:** „Mám zájem o nabídku fotovoltaické elektrárny pro svůj dům.“
- **Negativní příklad:** Jak funguje fotosyntéza? → `oos`.

#### Nabídka prodloužené záruky nebo okamžité výměny – kontaktujte mě telefonicky. — `services_warranty_or_replacement_callback`

- **Kdy přiřadit:** Výslovná žádost o telefonický kontakt ohledně nabídky prodloužené záruky nebo okamžité výměny.
- **Pozitivní příklad:** „Zavolejte mi prosím s nabídkou prodloužené záruky.“
- **Negativní příklad:** Co pokrývá moje prodloužená záruka? → `services_extended_warranty`.

#### Pošli to Alzaboxem — `services_send_via_alzabox`

- **Kdy přiřadit:** Odesílání vlastní zásilky službou Pošli to Alzaboxem, nikoli doručení běžné objednávky do boxu.
- **Pozitivní příklad:** „Chci přes Pošli to Alzaboxem odeslat balík kamarádovi, jak postupovat?“
- **Negativní příklad:** Mohu si nechat doručit svou objednávku do AlzaBoxu? → `order_delivery_options`.

### 4.3 Reklamace a vrácení zboží — `claims_and_returns`

Zákazník řeší reklamaci, vrácení zboží, problém s doručenou zásilkou nebo svoz starého spotřebiče. Počet koncových intentů: 9.

#### Stav reklamace — `claim_status`

- **Kdy přiřadit:** Zjištění stavu dosud probíhající reklamace, jejího průběhu nebo předpokládaného vyřízení.
- **Pozitivní příklad:** „Před týdnem jsem reklamoval monitor, v jaké fázi je oprava?“
- **Negativní příklad:** Reklamaci mi už uzavřeli, ale nesouhlasím s výsledkem. → `claim_completed_follow_up`.

#### Chci vrátit zboží — `return_goods`

- **Kdy přiřadit:** Vrácení zakoupeného zboží a postup vrácení; zákazník neřeší primárně závadu, doplňkovou službu ani výplatu peněz.
- **Pozitivní příklad:** „Objednaná klávesnice mi nevyhovuje, jak ji mohu vrátit?“
- **Negativní příklad:** Klávesnice nefunguje a chci ji reklamovat. → `claim_defective_goods`.

#### Chci reklamovat zboží — `claim_defective_goods`

- **Kdy přiřadit:** Zahájení běžné reklamace vadného výrobku, bez konkrétní doplňkové služby nebo zjevného poškození během dopravy.
- **Pozitivní příklad:** „Notebook po měsíci přestal fungovat, potřebuji založit reklamaci.“
- **Negativní příklad:** Po doručení jsem zjistil, že zásilka byla při přepravě poškozena. → `claim_damaged_shipment`.

#### Nahlásit poškozenou zásilku — `claim_damaged_shipment`

- **Kdy přiřadit:** Nahlášení poškození zásilky nebo jejího obsahu zjištěného při doručení, pokud jde o poškození zásilky jako takové.
- **Pozitivní příklad:** „Krabice po doručení byla promáčknutá a výrobek uvnitř praskl.“
- **Negativní příklad:** Ve správně doručeném balíku chybí nabíječka. → `claim_incomplete_shipment`.

#### Nahlásit nekompletní zásilku — `claim_incomplete_shipment`

- **Kdy přiřadit:** V doručené zásilce chybí objednaná položka, díl nebo příslušenství.
- **Pozitivní příklad:** „Dostal jsem notebook, ale v balení chybí napájecí adaptér.“
- **Negativní příklad:** Místo objednaného notebooku jsem dostal jiný model. → `claim_wrong_goods`.

#### Dorazilo mi jiné zboží — `claim_wrong_goods`

- **Kdy přiřadit:** Zákazník obdržel jiný výrobek, model nebo variantu než požadoval v objednávce.
- **Pozitivní příklad:** „Objednal jsem černá sluchátka, ale dorazila mi bílá.“
- **Negativní příklad:** Z objednaných dvou sluchátek dorazila jen jedny. → `claim_incomplete_shipment`.

#### Svoz starého elektrospotřebiče — `old_appliance_collection`

- **Kdy přiřadit:** Sjednání nebo řešení svozu starého elektrospotřebiče, např. při dovozu nového.
- **Pozitivní příklad:** „Při dodání nové lednice potřebuji odvézt tu starou.“
- **Negativní příklad:** Chci starý telefon vykoupit při nákupu nového. → `services_trade_in`.

#### Mám již vyřízenou reklamaci — `claim_completed_follow_up`

- **Kdy přiřadit:** Navazující dotaz nebo problém po ukončení reklamace, pokud není lépe vystižen zvláštním intentem.
- **Pozitivní příklad:** „Reklamaci jste už zamítli, jak mohu požádat o přezkoumání výsledku?“
- **Negativní příklad:** Reklamace stále probíhá, kdy bude hotová? → `claim_status`.

#### Nestihl/a jsem vyzvednout vyřízenou reklamaci z AlzaBoxu — `claim_alzabox_pickup_expired`

- **Kdy přiřadit:** Zmeškání lhůty pro vyzvednutí již vyřízené reklamace z AlzaBoxu a žádost o další postup.
- **Pozitivní příklad:** „Nestihl jsem z AlzaBoxu vyzvednout opravený telefon, kde si ho teď vyzvednu?“
- **Negativní příklad:** Chci prodloužit lhůtu vyzvednutí nové objednávky. → `order_change_or_extension`.

### 4.4 Můj účet — `my_account`

Zákazník řeší přístup k účtu, osobní údaje, zasílání nabídek nebo další požadavky dostupné v této sekci. Počet koncových intentů: 6.

#### Zapomenuté heslo — `account_forgotten_password`

- **Kdy přiřadit:** Obnova přístupu k účtu kvůli zapomenutému heslu, včetně problému s jeho resetem.
- **Pozitivní příklad:** „Zapomněl jsem heslo a nepřišel mi e-mail pro jeho obnovení.“
- **Negativní příklad:** Potřebuji změnit doručovací adresu uloženou v profilu. → `account_personal_data`.

#### Osobní údaje — `account_personal_data`

- **Kdy přiřadit:** Správa, změna nebo zpracování osobních údajů zákazníka v účtu, vyjma specifických intentů pro firemní údaje nebo marketing.
- **Pozitivní příklad:** „Jak si v zákaznickém účtu změním své telefonní číslo?“
- **Negativní příklad:** Jak si v účtu nastavím IČO pro firemní nákupy? → `account_business_purchase`.

#### Zrušení zasílání akčních nabídek — `account_marketing_unsubscribe`

- **Kdy přiřadit:** Zákazník požaduje ukončení zasílání marketingových e-mailů či akčních nabídek.
- **Pozitivní příklad:** „Přestaňte mi prosím posílat reklamní nabídky na e-mail.“
- **Negativní příklad:** Chci ukončit členství AlzaPlus+. → `services_alzaplus`.

#### Chci nakoupit na firmu — `account_business_purchase`

- **Kdy přiřadit:** Nastavení firemního profilu, uložení firemních fakturačních údajů v účtu nebo správa účtu pro nákup na firmu.
- **Pozitivní příklad:** „Kde v zákaznickém profilu uložím firemní IČO a DIČ pro další nákupy?“
- **Negativní příklad:** Jak zadám IČO pouze u této objednávky v košíku? → `order_business_purchase`.

#### Kariéra v Alza.cz — `account_careers`

- **Kdy přiřadit:** Zájem o práci v Alze, výběrové řízení nebo pracovní příležitosti.
- **Pozitivní příklad:** „Kde najdu volné pozice ve vašem skladu a jak se přihlásím?“
- **Negativní příklad:** Naše firma vám chce nabídnout obchodní spolupráci. → `other_cooperation`.

#### Nahlášení nezákonného obsahu — `account_report_illegal_content`

- **Kdy přiřadit:** Nahlášení údajně nezákonného obsahu, kdy se uživatel výslovně ptá na podání oznámení přes svůj zákaznický účet nebo sekci Můj účet.
- **Pozitivní příklad:** „Jak přes svůj zákaznický účet nahlásím recenzi, kterou považuji za nezákonnou?“
- **Negativní příklad:** Jak nahlásím nezákonný obsah přes sekci Ostatní? → `other_report_illegal_content`.

### 4.5 Ostatní — `other`

Zákazník řeší zpětnou vazbu, spolupráci, produktové dotazy nebo jiné požadavky zařazené do sekce Ostatní. Počet koncových intentů: 12.

#### Nahlášení chyby / návrh na zlepšení — `other_bug_report_or_suggestion`

- **Kdy přiřadit:** Nahlášení obecné technické chyby webu či služby nebo návrh na zlepšení fungování, pokud nejde o konkrétnější intent.
- **Pozitivní příklad:** „Na webu mi nefunguje filtrování produktů, můžete to opravit?“
- **Negativní příklad:** Mám zapomenuté heslo a nedaří se mi ho obnovit. → `account_forgotten_password`.

#### Spolupráce — `other_cooperation`

- **Kdy přiřadit:** Nabídka či projednání spolupráce s Alzou, např. mezi firmami, dodavatelem nebo tvůrcem obsahu.
- **Pozitivní příklad:** „Rádi bychom vám nabídli spolupráci při distribuci našich produktů.“
- **Negativní příklad:** Chtěl bych se u vás ucházet o zaměstnání. → `account_careers`.

#### Alza NEO splatnosti — `other_alza_neo_payment_due_dates`

- **Kdy přiřadit:** Termíny splatnosti, úhrady a problémy s platbami za existující pronájem prostřednictvím Alza NEO.
- **Pozitivní příklad:** „Kdy je splatná příští měsíční platba za můj pronajatý notebook?“
- **Negativní příklad:** Jak mám notebook vrátit po skončení pronájmu? → `services_device_rental`.

#### Pochvala nebo stížnost — `other_compliment_or_complaint`

- **Kdy přiřadit:** Obecná pochvala či stížnost na zkušenost s Alzou, zaměstnancem nebo službou, pokud není hlavním požadavkem konkrétní náprava z jiné třídy.
- **Pozitivní příklad:** „Rád bych pochválil zákaznickou podporu za vstřícné jednání.“
- **Negativní příklad:** Chci napsat recenzi na konkrétní AlzaBox. → `other_branch_and_alzabox_reviews`.

#### Ověření správného nastavení ceny u produktu — `other_product_price_verification`

- **Kdy přiřadit:** Žádost o prověření, zda je cena konkrétního produktu správná; nejde pouze o výběr produktu podle rozpočtu.
- **Pozitivní příklad:** „Monitor má na stránce jinou cenu než v košíku, ověříte správnou částku?“
- **Negativní příklad:** Doporučíte mi monitor do pěti tisíc korun? → `other_alzee_product_advice`.

#### Výběr velikosti prstenu — `other_ring_size_selection`

- **Kdy přiřadit:** Rada s určením nebo výběrem správné velikosti prstenu.
- **Pozitivní příklad:** „Pomůžete mi vybrat velikost prstenu podle obvodu prstu?“
- **Negativní příklad:** Jaké hodinky byste mi doporučili jako dárek? → `other_alzee_product_advice`.

#### Diplomatický prodej — `other_diplomatic_sales`

- **Kdy přiřadit:** Informace nebo řešení nákupu ve zvláštním režimu diplomatického prodeje.
- **Pozitivní příklad:** „Jak u vás mohu nakoupit zboží v režimu diplomatického prodeje?“
- **Negativní příklad:** Jak vystavím běžnou objednávku na firmu? → `order_business_purchase`.

#### Recenze poboček a Alzaboxů — `other_branch_and_alzabox_reviews`

- **Kdy přiřadit:** Zveřejnění či řešení hodnocení konkrétní pobočky nebo AlzaBoxu.
- **Pozitivní příklad:** „Chtěl bych zanechat hodnocení AlzaBoxu na sídlišti, kde to lze udělat?“
- **Negativní příklad:** Rád bych obecně pochválil vaši zákaznickou podporu. → `other_compliment_or_complaint`.

#### Alzee - dotazy a rady k produktům — `other_alzee_product_advice`

- **Kdy přiřadit:** Dotaz na vlastnosti, kompatibilitu, výběr nebo používání produktu bez konkrétnějšího intentu.
- **Pozitivní příklad:** „Hodí se tento monitor k mému notebooku přes USB-C?“
- **Negativní příklad:** K monitoru mi v zásilce chybí objednaný kabel. → `claim_incomplete_shipment`.

#### Výkup - číslo účtu — `other_trade_in_bank_account`

- **Kdy přiřadit:** Zadání, změna či oprava bankovního účtu určeného pro vyplacení částky z výkupu zařízení.
- **Pozitivní příklad:** „Zadal jsem chybné číslo účtu pro vyplacení výkupu telefonu, jak ho změním?“
- **Negativní příklad:** Jak mohu využít výkup telefonu při nákupu nového? → `services_trade_in`.

#### Žádost o EUDR údaje k produktu — `other_eudr_product_information`

- **Kdy přiřadit:** Žádost o údaje ke konkrétnímu produktu v souvislosti s požadavky EUDR.
- **Pozitivní příklad:** „Potřebuji k tomuto produktu podklady související s EUDR, můžete mi je poslat?“
- **Negativní příklad:** Je tento produkt vyroben z recyklovaného materiálu? → `other_alzee_product_advice`.

#### Nahlášení nezákonného obsahu — `other_report_illegal_content`

- **Kdy přiřadit:** Nahlášení údajně nezákonného obsahu obecnou cestou nebo přes sekci Ostatní, bez výslovného požadavku na podání přes zákaznický účet.
- **Pozitivní příklad:** „Našel jsem recenzi, kterou považuji za nezákonnou, jak ji mohu nahlásit?“
- **Negativní příklad:** Jak v sekci Můj účet podám oznámení nezákonného obsahu? → `account_report_illegal_content`.

### 4.6 Mimo doménu Alzy (OOS) — `out_of_scope`

Uživatel pokládá dotaz, který nesouvisí s Alzou, nakupováním ani zákaznickou podporou e-shopu. Počet koncových intentů: 1.

#### Dotaz mimo doménu — `oos`

- **Kdy přiřadit:** Dotaz skutečně mimo doménu Alzy, nakupování a její zákaznické podpory; nesmí jít pouze o obtížně zařaditelný zákaznický požadavek.
- **Pozitivní příklad:** „Kdo napsal román Babička?“
- **Negativní příklad:** Který notebook se hodí na programování? → `other_alzee_product_advice`.

## 5. Rozlišování podobných intentů

Některé třídy mají podobné názvy, protože vycházejí z různých sekcí zákaznické podpory. Samotná sekce, ze které byl intent převzat, není při klasifikaci uživatelského textu vždy rozpoznatelná. Následující pravidla jsou navržené konvence pro jednoznačnější anotaci, nikoli ověřená vlastnost všech dosavadních dat.

| Podobné intenty | Rozhodovací pravidlo |
| --- | --- |
| `order_pay_in_three` / `services_pay_in_three` | Konkrétní volba metody úhrady při vytváření objednávky / obecné podmínky služby nebo správa již sjednané platby na třetinku. Jestliže text oba požadavky spojuje bez určitelného hlavního cíle, odložit k revizi. |
| `order_device_rental` / `services_device_rental` | Objednání konkrétního pronájmu / obecná informace nebo průběh pronájmu. Pouhá zmínka o produktu nevystačí k rozlišení. |
| `order_business_purchase` / `account_business_purchase` | Firemní údaje pro konkrétní objednávku / nastavení nebo uložení firemních údajů do zákaznického účtu. |
| `account_report_illegal_content` / `other_report_illegal_content` | Výslovný požadavek na nahlášení pomocí účtu / obecné nahlášení nebo sekce Ostatní. Není-li cesta součástí požadavku, použít obecnou třídu jako výchozí. |
| `order_invoice_request` / `order_invoice_or_credit_note_payment` / `order_payment_refund` | Získání dokladu / úhrada faktury či vyplacení konkrétního dobropisu / vrácení zaplacených peněz obecně. |
| `claim_defective_goods` / `claim_status` / `claim_completed_follow_up` | Zahájení reklamace / stav probíhající reklamace / navazující řešení uzavřené reklamace. |
| `claim_damaged_shipment` / `claim_defective_goods` | Poškození zásilky zjištěné v souvislosti s doručením / závada výrobku řešená běžnou reklamací. Samotná zmínka o nefunkčním výrobku nestačí k určení poškození při doručení. |
| `claim_incomplete_shipment` / `claim_wrong_goods` | Chybějící položka nebo součást / doručená odlišná položka či varianta. |
| `return_goods` / `services_return_within_sixty_days` | Běžný požadavek na vrácení / výslovné využití služby vrácení zboží do 60 dnů. |
| `claim_defective_goods` / `services_extended_warranty` / `services_immediate_replacement` | Běžná reklamace / využití prodloužené záruky / využití okamžité výměny. Doplňková služba musí být v požadavku rozpoznatelná. |
| `services_warranty_or_replacement_callback` / `services_extended_warranty` / `services_immediate_replacement` | Specifická žádost o telefonickou nabídku má přednost před obecným dotazem na službu. Pouhý požadavek na zavolání kvůli již rozpracovanému problému nestačí. |
| `services_shipment_insurance` / `services_damage_and_theft_insurance` / `services_insurance_withdrawal` | Pojištění přepravy / pojištění zařízení proti rozbití a krádeži / odstoupení od smlouvy o pojištění. |
| `services_trade_in` / `other_trade_in_bank_account` / `old_appliance_collection` | Výkup nebo použití starého zařízení při nákupu / bankovní účet pro výplatu z výkupu / odvoz starého elektrospotřebiče. |
| `services_device_rental` / `other_alza_neo_payment_due_dates` | Správa pronájmu / konkrétní platba nebo její splatnost u Alza NEO. |
| `order_change_or_extension` / `claim_alzabox_pickup_expired` | Prodloužení či změna objednávky / zmeškané vyzvednutí vyřízené reklamace. |
| `other_compliment_or_complaint` / `other_branch_and_alzabox_reviews` | Obecná zpětná vazba / hodnocení konkrétní pobočky či AlzaBoxu. Pokud je hlavním cílem řešit konkrétní objednávku nebo reklamaci, použít příslušný konkrétní intent. |
| `other_bug_report_or_suggestion` / ostatní zákaznické intenty | Obecná chyba webu nebo návrh na zlepšení / konkrétní požadavek, např. reset hesla či prověření ceny. |

## 6. Výpovědi mimo doménu (OOS)

Třída `oos` označuje požadavky nesouvisející s doménou zákaznické podpory Alzy. V aktuálním datasetu jsou její výpovědi převzaty z české datové sady CS SQuAD.

Příklady:

| Výpověď | Rozhodnutí | Důvod |
| --- | --- | --- |
| Jaké bude zítra počasí? | `oos` | Obecná informace mimo doménu. |
| Kolik je 15 krát 12? | `oos` | Samostatná matematická otázka mimo doménu. |
| Kdo napsal Babičku? | `oos` | Obecná znalostní otázka. |
| Prodáváte knihu Babička v tištěném vydání? | `other_alzee_product_advice` | Produktový dotaz v kontextu obchodu. |
| Koupil jsem notebook, ale nefunguje mi klávesnice a chci ho reklamovat. | `claim_defective_goods` | Jednoznačný zákaznický požadavek. |
| Dobrý den, potřebuji pomoct. | Revize | Není znám konkrétní požadavek ani to, že je mimo doménu. |

Rozhodujícím znakem není délka zprávy, použití odborných slov ani to, zda obsahuje název Alza. Pro budoucí rozšíření sady je vhodné zahrnout i obtížnější OOS příklady, které jazykově připomínají zákaznické výpovědi, ale skutečně nesouvisejí s podporovanou doménou (např. žádost o pomoc s vrácením knihy do veřejné knihovny).

Zákaznický požadavek v doméně, pro který taxonomie nemá odpovídající třídu, se označí k revizi jako nepokrytý intent. Není automaticky označen jako `oos`; současná definice OOS totiž označuje požadavky mimo doménu, ne všechny nepokryté třídy.

## 7. Nejednoznačné výpovědi a více požadavků

Současný dataset je určen pro klasifikaci do jedné třídy. Výpověď s více požadavky lze přiřadit k jednomu intentu pouze tehdy, když je hlavní požadavek z textu jasný a ostatní informace tvoří jeho kontext.

| Výpověď | Rozhodnutí |
| --- | --- |
| Monitor už dva dny nedorazil, kdy ho dostanu? | `order_delay` |
| Monitor nedorazil a potřebuji fakturu pro účetní co nejdříve. | Revize, pokud není jasné, zda je hlavním požadavkem doručení, nebo faktura. |
| Reklamace je vyřízená, ale nestihl jsem si monitor vyzvednout z AlzaBoxu. Co mám dělat? | `claim_alzabox_pickup_expired` |
| Potřebuji změnit adresu. | Revize – není zřejmé, zda jde o adresu konkrétní objednávky, nebo údaj uložený v účtu. |
| Jak fungují platby na třetinku? | `services_pay_in_three`, protože jde o obecný dotaz na službu. |
| Chci koupit monitor na třetinku, ale potřebuji zjistit i podmínky služby. | Podle hlavního požadavku; při nejasnosti revize. |

Při revizi je možné evidovat dva kandidátní intenty a krátkou poznámku, proč je výpověď sporná. Výpovědi s několika rovnocennými požadavky se do jednoznačné jednovýstupové trénovací sady nepřidávají bez další úpravy nebo vyjasnění.

Revize je pracovní stav, nikoli nová klasifikační třída. Hodnota `review` tedy nenahrazuje `intent_id` ve výsledných JSONL souborech.

## 8. Kontrola kvality anotací

Při budoucí kontrole dat je vhodné ověřit:

- zda přiřazený koncový intent existuje v taxonomii;
- zda hlavní kategorie odpovídá koncovému intentu;
- zda výpověď skutečně vyjadřuje přiřazený záměr;
- zda výpověď neobsahuje několik nesouvisejících stejně důležitých požadavků;
- zda OOS výpovědi skutečně nesouvisejí s podporovanou doménou;
- zda neexistují totožné nebo významově téměř shodné výpovědi s různými štítky;
- zda nejsou ve výpovědích skutečné osobní údaje.

Pokud nezávisle anotovaný štítek nesouhlasí s původním, je vhodné uložit původní štítek, navržený nový štítek a důvod změny. Po změně dat je nutné znovu vytvořit odpovídající rozdělení train/validation/test a zkontrolovat, že nedošlo k úniku stejných nebo téměř stejných vzorků mezi množinami.

Automatické ověření struktury, délky či duplicit je užitečné, ale nenahrazuje významovou kontrolu člověkem. Zvláště u překrývajících se intentů tento manuál představuje návrh upřesnění hranic tříd. Při kontrole může být potřeba pravidla upravit, případně po dohodě sloučit nerozlišitelné třídy. Taková změna by již vyžadovala aktualizaci taxonomie i vyhodnocení modelů.

